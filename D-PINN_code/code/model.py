"""Legacy PirateNet and explicit E7.3 literature-recipe architectures.

For PirateNet, the trainable Fourier kernel, direct RWF scale g, residual gates,
zero-initialized alpha, and bias-free physics-initialized head follow archs.py.
PyTorch and JAX random number streams are different: seeds do not imply equal
initial arrays across backends. All input rows are ordered (t, x).
"""
from __future__ import annotations

import math
import torch
from torch import nn


class RandomWeightFactorizedLinear(nn.Module):
    """JAX-layout Dense: weight = v * g, shape (input_dim, output_dim)."""

    def __init__(self, input_dim: int, output_dim: int, mean: float = 1.0,
                 std: float = 0.1) -> None:
        super().__init__()
        if min(input_dim, output_dim) < 1 or std < 0:
            raise ValueError("Dense dimensions must be positive and RWF std nonnegative")
        weight = torch.empty(input_dim, output_dim)
        # jax.nn.initializers.glorot_normal uses a variance-corrected normal
        # truncated at two pre-truncation standard deviations.
        sigma = math.sqrt(2.0 / (input_dim + output_dim)) / 0.87962566103423978
        nn.init.trunc_normal_(weight, std=sigma, a=-2 * sigma, b=2 * sigma)
        scale = torch.empty(output_dim).normal_(mean, std).exp_()
        self.g = nn.Parameter(scale)
        self.v = nn.Parameter(weight / scale)
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs @ (self.g * self.v) + self.bias


class PIModifiedBottleneck(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, nonlinearity: float,
                 reparam_mean: float, reparam_std: float) -> None:
        super().__init__()
        self.dense1 = RandomWeightFactorizedLinear(embed_dim, hidden_dim, reparam_mean, reparam_std)
        self.dense2 = RandomWeightFactorizedLinear(hidden_dim, hidden_dim, reparam_mean, reparam_std)
        self.dense3 = RandomWeightFactorizedLinear(hidden_dim, embed_dim, reparam_mean, reparam_std)
        self.alpha = nn.Parameter(torch.full((1,), float(nonlinearity)))

    def forward(self, inputs: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.dense1(inputs))
        h = h * u + (1 - h) * v
        h = torch.tanh(self.dense2(h))
        h = h * u + (1 - h) * v
        h = torch.tanh(self.dense3(h))
        return self.alpha * h + (1 - self.alpha) * inputs


class PirateNet(nn.Module):
    """Official three-block PirateNet structure, with a scalar PDE output.

    Call set_pi_init(coefficients) before constructing an optimizer. It replaces
    the ordinary RWF output Dense with the official bias-free trainable pi_init
    matrix. A checkpoint using that head must be loaded into the same head type.
    """

    def __init__(self, hidden_dim: int = 256, num_blocks: int = 3,
                 embed_dim: int = 256, embed_scale: float = 1.0,
                 nonlinearity: float = 0.0, reparam_mean: float = 1.0,
                 reparam_std: float = 0.1) -> None:
        super().__init__()
        if embed_dim < 2 or embed_dim % 2:
            raise ValueError("embed_dim must be a positive even integer")
        if num_blocks < 1 or hidden_dim < 1 or embed_scale <= 0:
            raise ValueError("num_blocks, hidden_dim, and embed_scale must be positive")
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.fourier_kernel = nn.Parameter(torch.empty(2, embed_dim // 2).normal_(0, embed_scale))
        self.u = RandomWeightFactorizedLinear(embed_dim, hidden_dim, reparam_mean, reparam_std)
        self.v = RandomWeightFactorizedLinear(embed_dim, hidden_dim, reparam_mean, reparam_std)
        self.blocks = nn.ModuleList([
            PIModifiedBottleneck(embed_dim, hidden_dim, nonlinearity, reparam_mean, reparam_std)
            for _ in range(num_blocks)
        ])
        self.head = RandomWeightFactorizedLinear(embed_dim, 1, reparam_mean, reparam_std)
        self.register_parameter("pi_head", None)

    def embedding(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.shape[-1] != 2:
            raise ValueError("PirateNet expects (..., 2) inputs in (t, x) order")
        phase = inputs @ self.fourier_kernel
        return torch.cat((torch.cos(phase), torch.sin(phase)), dim=-1)

    def features(self, inputs: torch.Tensor) -> torch.Tensor:
        h = self.embedding(inputs)
        u, v = torch.tanh(self.u(h)), torch.tanh(self.v(h))
        for block in self.blocks:
            h = block(h, u, v)
        return h

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        h = self.features(inputs)
        return h @ self.pi_head if self.pi_head is not None else self.head(h)

    @torch.no_grad()
    def set_pi_init(self, coefficients: torch.Tensor) -> None:
        coefficients = torch.as_tensor(coefficients, device=self.fourier_kernel.device,
                                       dtype=self.fourier_kernel.dtype)
        if coefficients.numel() == self.embed_dim:
            coefficients = coefficients.reshape(self.embed_dim, 1)
        if coefficients.shape != (self.embed_dim, 1):
            raise ValueError(f"physics initialization requires shape ({self.embed_dim}, 1)")
        if not torch.isfinite(coefficients).all():
            raise ValueError("physics initialization coefficients must be finite")
        self.head = None
        self.pi_head = nn.Parameter(coefficients.detach().clone())


class RecipeInput(nn.Module):
    """Explicit author input transforms; callers always supply physical (t, x)."""

    def __init__(self, config, problem, dtype):
        super().__init__()
        self.kind = config.get('input_transform', 'raw_xt')
        self.t_min, self.t_max = float(problem.t_min), float(problem.t_max)
        self.x_min, self.x_max = float(problem.x_min), float(problem.x_max)
        self.normalized_time = bool(config.get('normalized_time', False))
        self.constant_feature = bool(config.get('constant_feature', False))
        self.fourier_order = config.get('fourier_order', 'sin_cos')
        if self.fourier_order not in ('sin_cos', 'cos_sin'):
            raise ValueError('Unknown Fourier feature order')
        modes = int(config.get('fourier_modes', 10))
        if self.kind == 'fourier_periodic':
            if problem.boundary_kind != 'periodic' or modes < 1:
                raise ValueError('Periodic Fourier recipe requires a periodic problem and positive modes')
            self.register_buffer('modes', torch.arange(1, modes + 1, dtype=dtype))
            self.output_dim = 2 * modes + 1 + int(self.constant_feature)
        elif self.kind in ('raw_xt', 'normalized_xt'):
            self.output_dim = 2
        else:
            raise ValueError(f'Unknown recipe input transform: {self.kind}')

    def forward(self, points):
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError('Recipe models require (N, 2) physical (t, x) coordinates')
        t, x = points[:, :1], points[:, 1:2]
        if self.kind == 'raw_xt':
            return torch.cat((x, t), dim=1)
        xn = 2 * (x - self.x_min) / (self.x_max - self.x_min) - 1
        tn = 2 * (t - self.t_min) / (self.t_max - self.t_min) - 1
        if self.kind == 'normalized_xt':
            return torch.cat((xn, tn), dim=1)
        phase = math.pi * xn * self.modes[None, :]
        # RBA uses cos/sin of physical x; BRDR uses sin/cos of normalized x.
        # These coincide on the locked [-1, 1] spatial domain.
        trig = ((torch.sin(phase), torch.cos(phase)) if self.fourier_order == 'sin_cos'
                else (torch.cos(phase), torch.sin(phase)))
        features = [*trig, tn if self.normalized_time else t]
        if self.constant_feature:
            features.append(torch.ones_like(t))
        return torch.cat(features, dim=1)


def _recipe_linear(n_in, n_out, initializer, dtype):
    layer = nn.Linear(n_in, n_out, dtype=dtype)
    if initializer == 'torch_default':
        return layer
    if initializer == 'glorot_truncated_normal':
        sigma = math.sqrt(2 / (n_in + n_out)) / 0.87962566103423978
        nn.init.trunc_normal_(layer.weight, std=sigma, a=-2*sigma, b=2*sigma)
    elif initializer in ('glorot_normal', 'glorot_normal_keep_bias'):
        nn.init.xavier_normal_(layer.weight)
    else:
        raise ValueError(f'Unknown recipe initializer: {initializer}')
    if initializer != 'glorot_normal_keep_bias':
        nn.init.zeros_(layer.bias)
    return layer


class RecipeMLP(nn.Module):
    """Tanh MLP/mMLP with declared input and exact-condition transforms.

    SA/gPINN/RAD use ordinary dense layers. BRDR and RBA retain their respective
    two-encoder blending conventions; no PirateNet mechanisms are inserted.
    """

    def __init__(self, config, problem, dtype):
        super().__init__()
        self.input_map = RecipeInput(config, problem, dtype)
        width, depth = int(config['width']), int(config['depth'])
        if min(width, depth) < 1:
            raise ValueError('Recipe width/depth must be positive')
        self.modified = config['kind'] == 'paper_modified_mlp'
        self.gate_blend = config.get('gate_blend', 'z_u')
        if self.gate_blend not in ('z_u', 'z_v'):
            raise ValueError('Unknown modified-MLP blend')
        initializer = config.get('initializer', 'glorot_normal')
        nin = self.input_map.output_dim
        self.layers = nn.ModuleList([
            _recipe_linear(a, b, initializer, dtype)
            for a, b in zip([nin] + [width]*depth, [width]*depth + [1])
        ])
        if self.modified:
            self.encoder_u = _recipe_linear(nin, width, initializer, dtype)
            self.encoder_v = _recipe_linear(nin, width, initializer, dtype)
        self.output_transform = config.get('output_transform', 'identity')
        if self.output_transform not in ('identity', 'hard_burgers_time', 'hard_burgers_exp'):
            raise ValueError('Unknown recipe output transform')
        if self.output_transform != 'identity':
            domain = (problem.x_min, problem.x_max, problem.t_min)
            if problem.name != 'burgers' or domain != (-1., 1., 0.):
                raise ValueError('Locked Burgers hard transform requires x=[-1,1], t_min=0')

    def forward(self, points):
        h = self.input_map(points)
        if self.modified:
            u, v = torch.tanh(self.encoder_u(h)), torch.tanh(self.encoder_v(h))
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
            if self.modified:
                h = h*u + (1-h)*v if self.gate_blend == 'z_u' else (1-h)*u + h*v
        result = self.layers[-1](h)
        if self.output_transform != 'identity':
            t, x = points[:, :1], points[:, 1:2]
            time_factor = t if self.output_transform == 'hard_burgers_time' else -torch.expm1(-t)
            result = -torch.sin(math.pi*x) + (1-x.square()) * time_factor * result
        return result


def build_model(cfg, problem):
    """Construct an explicit E7.3 recipe, retaining legacy frozen configs."""
    mc = cfg['model']
    kind = mc.get('kind')
    if kind is None:
        if cfg.get('recipe_protocol'):
            raise ValueError('Complete recipes require an explicit model.kind')
        kind = 'plain_mlp' if cfg['profile'] == 'plain' else 'piratenet'
    dtype_name = cfg.get('dtype', 'float32')
    if dtype_name not in ('float32', 'float64'):
        raise ValueError('Recipe dtype must be float32 or float64')
    dtype = getattr(torch, dtype_name)
    if kind == 'piratenet':
        model = PirateNet(hidden_dim=mc['width'], embed_dim=mc['embed_dim'],
                          num_blocks=mc['num_blocks'])
    elif kind == 'plain_mlp':
        from plain_components import PlainMLP
        model = PlainMLP(mc['width'], mc['depth'])
    elif kind in ('paper_mlp', 'paper_modified_mlp'):
        model = RecipeMLP(mc, problem, dtype)
    else:
        raise ValueError(f'Unknown model.kind: {kind}')
    return model.to(dtype=dtype)
