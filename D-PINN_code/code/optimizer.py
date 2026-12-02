"""Author SOAP plus the pinned jaxpi/Optax training transformations.

SOAP is imported without changes from vendor/soap. This wrapper reproduces
Optax 0.2.4 schedule_free, including its averaging LR counter starting at one
(the inner SOAP LR counter starts at zero). The official controls clip before
both transforms. The BRDR main arm explicitly disables this clip; finite
gradient checks remain active and the author SOAP implementation is unchanged.
Training and ordinary evaluation keep the y parameters, as jaxpi does.

PyTorch SOAP and jaxpi's separately maintained JAX SOAP are distinct ports;
floating point, eigensolver, epsilon placement, and internal state updates need
not produce bitwise equal trajectories. See the project porting notes.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import math
from typing import Any, Iterable, Mapping

import torch

try:
    from .vendor.soap.soap import SOAP
except ImportError:
    from vendor.soap.soap import SOAP


DEFAULT_OPTIMIZER_CONFIG = {
    "learning_rate": 1e-3, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8,
    "warmup_steps": 5000, "decay_steps": 1000, "decay_rate": 0.9,
    "staircase": False, "precondition_frequency": 2, "weight_decay": 0.0,
    "max_precond_dim": 10000, "merge_dims": False, "precondition_1d": False,
    "normalize_grads": False, "schedule_free": True, "schedule_free_beta1": 0.9,
    "weight_lr_power": 2.0, "clip_norm": 1.0, "gradient_clip": True,
}


def official_learning_rate(step: int, config: Mapping[str, Any] | None = None) -> float:
    """Linear 0 -> 1e-3 / 5000 steps, then continuous exponential .9 / 1000."""
    cfg = DEFAULT_OPTIMIZER_CONFIG | dict(config or {})
    if step < 0:
        raise ValueError("step must be nonnegative")
    warmup = int(cfg["warmup_steps"])
    if warmup > 0 and step < warmup:
        return float(cfg["learning_rate"]) * step / warmup
    exponent = max(step - warmup, 0) / float(cfg["decay_steps"])
    if cfg["staircase"]:
        exponent = math.floor(exponent)
    return float(cfg["learning_rate"]) * float(cfg["decay_rate"]) ** exponent


class OfficialSOAP:
    """Complete-state SOAP/Schedule-Free wrapper used by every experiment arm.

    No train/eval swap is implicit: model.eval() continues to evaluate y.
    averaged_parameters() is an explicit optional context for inspecting x.
    Snapshots must include both model.state_dict() and this state_dict().
    """

    def __init__(self, parameters: Iterable[torch.nn.Parameter],
                 config: Mapping[str, Any] | None = None,
                 *, base_optimizer: torch.optim.Optimizer | None = None) -> None:
        supplied = dict(config or {})
        # Official config calls this field lr in some downstream scripts.
        if "lr" in supplied and "learning_rate" not in supplied:
            supplied["learning_rate"] = supplied.pop("lr")
        self.config = DEFAULT_OPTIMIZER_CONFIG | supplied
        cfg = self.config
        if cfg["weight_decay"] != 0:
            raise ValueError("This faithful jaxpi wrapper requires official weight_decay=0")
        if not 0 < cfg["schedule_free_beta1"] <= 1:
            raise ValueError("schedule_free_beta1 must be in (0, 1]")
        if cfg["warmup_steps"] < 0 or cfg["decay_steps"] <= 0 or cfg["decay_rate"] <= 0:
            raise ValueError("Invalid warmup/decay schedule")
        if cfg["learning_rate"] < 0 or cfg["clip_norm"] <= 0:
            raise ValueError("learning_rate must be nonnegative and clip_norm positive")
        if not isinstance(cfg["gradient_clip"], bool):
            raise ValueError("gradient_clip must be boolean")
        if cfg.get("grad_accum_steps", 0) > 1:
            raise ValueError("Apply accumulation in the trainer; official grad_accum_steps is zero")
        self.parameters = list(parameters)
        if not self.parameters:
            raise ValueError("An optimizer requires parameters")
        self.base = base_optimizer if base_optimizer is not None else SOAP(
            self.parameters, lr=official_learning_rate(0, cfg),
            betas=(cfg["beta1"], cfg["beta2"]), eps=cfg["eps"],
            weight_decay=0.0, precondition_frequency=cfg["precondition_frequency"],
            max_precond_dim=cfg["max_precond_dim"], merge_dims=cfg["merge_dims"],
            precondition_1d=cfg["precondition_1d"], normalize_grads=cfg["normalize_grads"],
            correct_bias=True,
        )
        if [id(p) for g in self.base.param_groups for p in g["params"]] != [id(p) for p in self.parameters]:
            raise ValueError("base_optimizer must use exactly the provided parameter order")
        self.z = [p.detach().clone() for p in self.parameters]
        self.step_index = 0
        self.weight_sum = 0.0
        self.max_lr = 0.0
        self.last_grad_norm = 0.0
        self.last_lr = self.current_lr
        self.last_clip_applied = False
        self.last_update_norm = 0.0
        self.train_mode = True

    @property
    def param_groups(self):
        return self.base.param_groups

    @property
    def state(self):
        return self.base.state

    @property
    def current_lr(self) -> float:
        """Learning rate of the next inner SOAP update."""
        return official_learning_rate(self.step_index, self.config)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _clip_gradients(self, enabled=True) -> None:
        """Always inspect finite gradients; optionally apply the official clip."""
        gradients = [p.grad for p in self.parameters if p.grad is not None]
        if not gradients:
            self.last_grad_norm, self.last_clip_applied = 0.0, False
            return
        if any(g.is_sparse for g in gradients):
            raise ValueError("SOAP requires dense gradients")
        norm = torch.sqrt(sum(g.square().sum() for g in gradients))
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite global gradient norm; optimizer state was not updated")
        self.last_grad_norm = float(norm)
        threshold = float(self.config["clip_norm"])
        self.last_clip_applied = enabled and self.last_grad_norm >= threshold
        if self.last_clip_applied:
            # Optax has no epsilon in this denominator.
            scale = threshold / norm
            for grad in gradients:
                grad.mul_(scale)

    @torch.no_grad()
    def step(self, closure=None):
        if not self.train_mode:
            raise RuntimeError("Cannot optimize while averaged_parameters() is active")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # clip_by_global_norm belongs to the official schedule_free chain.
        # Main BRDR disables only this transform, not validation or SOAP/SF.
        self._clip_gradients(enabled=self.config["schedule_free"] and self.config["gradient_clip"])
        self.last_lr = self.current_lr
        for group in self.param_groups:
            group["lr"] = self.last_lr
        if not self.config["schedule_free"]:
            before = [p.detach().clone() for p in self.parameters]
            self.base.step()
            self._record_update_norm(before)
            self.step_index += 1
            return loss

        beta = float(self.config["schedule_free_beta1"])
        # Optax schedule_free starts its schedule counter at 1, unlike SOAP.
        sf_lr = official_learning_rate(self.step_index + 1, self.config)
        self.max_lr = max(self.max_lr, sf_lr)
        weight = self.max_lr ** float(self.config["weight_lr_power"])
        new_weight_sum = self.weight_sum + weight
        fraction = weight / new_weight_sum if new_weight_sum else 0.0
        old_y = [p.detach().clone() for p in self.parameters]
        previous_x = [(y - (1 - beta) * z) / beta for y, z in zip(old_y, self.z)]

        # Gradients were computed at y. With official zero weight decay, SOAP's
        # update depends on those gradients/state, not parameter values. Apply
        # the update directly to z to avoid subtracting two nearly equal y's.
        for p, z in zip(self.parameters, self.z):
            p.copy_(z)
        try:
            self.base.step()
        except Exception:
            for p, y in zip(self.parameters, old_y):
                p.copy_(y)
            raise
        for p, z, x in zip(self.parameters, self.z, previous_x):
            z.copy_(p)
            x.mul_(1 - fraction).add_(z, alpha=fraction)
            p.copy_(beta * x + (1 - beta) * z)
        self.weight_sum = new_weight_sum
        self._record_update_norm(old_y)
        self.step_index += 1
        return loss

    @torch.no_grad()
    def _record_update_norm(self, before):
        norm = torch.sqrt(sum((p - old).square().sum() for p, old in zip(self.parameters, before)))
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite parameter update; training stopped without a fallback policy")
        self.last_update_norm = float(norm)

    @contextmanager
    @torch.no_grad()
    def averaged_parameters(self):
        """Temporarily expose SF x, explicitly; ordinary evaluations use y."""
        if not self.train_mode:
            raise RuntimeError("averaged_parameters contexts cannot be nested")
        y_parameters = [p.detach().clone() for p in self.parameters]
        self.train_mode = False
        try:
            if self.config["schedule_free"]:
                beta = float(self.config["schedule_free_beta1"])
                for p, z in zip(self.parameters, self.z):
                    p.copy_((p - (1 - beta) * z) / beta)
            yield
        finally:
            for p, y in zip(self.parameters, y_parameters):
                p.copy_(y)
            self.train_mode = True

    def state_dict(self) -> dict[str, Any]:
        if not self.train_mode:
            raise RuntimeError("Save checkpoints in training y state, outside averaged_parameters()")
        return {
            "format_version": 1, "base_optimizer": deepcopy(self.base.state_dict()),
            "config": deepcopy(self.config), "z": [z.detach().clone() for z in self.z],
            "step_index": self.step_index, "weight_sum": self.weight_sum,
            "max_lr": self.max_lr, "train_mode": self.train_mode,
            "last_lr": self.last_lr, "last_grad_norm": self.last_grad_norm,
            "last_clip_applied": self.last_clip_applied,
            "last_update_norm": self.last_update_norm,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        state = deepcopy(dict(state_dict))
        if state.get("format_version") != 1 or not state.get("train_mode", False):
            raise ValueError("Unsupported checkpoint format or non-training parameter state")
        if len(state["z"]) != len(self.parameters):
            raise ValueError("Optimizer checkpoint parameter count mismatch")
        if state["config"] != self.config:
            raise ValueError("Optimizer checkpoint configuration differs from this optimizer")
        for p, z in zip(self.parameters, state["z"]):
            if p.shape != z.shape:
                raise ValueError("Optimizer checkpoint parameter shape mismatch")
        self.base.load_state_dict(state["base_optimizer"])
        self.z = [z.to(device=p.device, dtype=p.dtype).clone()
                  for p, z in zip(self.parameters, state["z"])]
        self.step_index = int(state["step_index"])
        self.weight_sum = float(state["weight_sum"])
        self.max_lr = float(state["max_lr"])
        self.last_lr = float(state["last_lr"])
        self.last_grad_norm = float(state["last_grad_norm"])
        self.last_clip_applied = bool(state["last_clip_applied"])
        self.last_update_norm = float(state.get("last_update_norm", 0.0))
        self.train_mode = True


def create_optimizer(model: torch.nn.Module, config: Mapping[str, Any] | None = None) -> OfficialSOAP:
    config = dict(config or {})
    kind = config.pop("kind", "soap")
    if kind == "adam":
        from plain_components import PlainAdam
        return PlainAdam(model.parameters(), config)
    if kind == "lbfgs":
        return IterationLBFGS(model.parameters(), config)
    if kind != "soap":
        raise ValueError("Unknown optimizer kind")
    return OfficialSOAP(model.parameters(), config)


class IterationLBFGS:
    """One persistent L-BFGS inner iteration per safe, checkpointable call.

    PyTorch's strong-Wolfe implementation replaces the authors' SciPy/TF
    optimizers in the declared port. Function evaluations are not optimizer
    iterations. History survives calls and is reset only at recipe boundaries.
    The caller must keep data, masks and objective coefficients fixed in closure.
    """
    def __init__(self, parameters, config):
        self.parameters = list(parameters)
        self.config = dict(config)
        self.tolerance_grad = float(config.get('tolerance_grad', 1.e-8))
        self.tolerance_change = float(config.get('tolerance_change', 1.e-12))
        self.base = torch.optim.LBFGS(self.parameters,
            lr=float(config.get('learning_rate', 1.)), max_iter=1,
            max_eval=int(config.get('max_eval', 30)),
            history_size=int(config.get('history_size', 50)),
            tolerance_grad=self.tolerance_grad,
            tolerance_change=self.tolerance_change, line_search_fn='strong_wolfe')
        self.last_inner_iterations = self.last_func_evals = 0
        self.last_grad_norm = self.last_update_norm = 0.
        self.last_stop_reason = None
        self.evaluation_kind = 'optimizer'

    @property
    def current_lr(self):
        return self.base.param_groups[0]['lr']

    def zero_grad(self):
        self.base.zero_grad(set_to_none=True)

    def _state(self):
        return self.base.state.get(self.parameters[0], {})

    def step(self, closure):
        before_iterations = int(self._state().get('n_iter', 0))
        before = torch.cat([p.detach().reshape(-1) for p in self.parameters]).clone()
        observed = []
        def checked_closure():
            loss = closure()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite L-BFGS objective')
            for p in self.parameters:
                if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                    raise FloatingPointError('Nonfinite L-BFGS gradient')
            observed.append(float(loss.detach()))
            return loss
        self.evaluation_kind = 'optimizer'
        result = self.base.step(checked_closure)
        # Strong-Wolfe may accept an earlier bracket endpoint: the last trial's
        # loss/parameter gradients need not belong to the accepted parameters.
        # Re-evaluate the accepted point before interpreting any tolerance.
        self.evaluation_kind = 'accepted_point'
        with torch.enable_grad():
            checked_closure()
        self.evaluation_kind = 'optimizer'
        self.last_inner_iterations = int(self._state().get('n_iter', 0))-before_iterations
        self.last_func_evals = len(observed)
        if self.last_inner_iterations not in (0, 1):
            raise RuntimeError('L-BFGS exceeded the one-inner-iteration budget boundary')
        after = torch.cat([p.detach().reshape(-1) for p in self.parameters])
        change = after-before
        self.last_update_norm = float(torch.linalg.vector_norm(change))
        grads = [p.grad.detach().reshape(-1) for p in self.parameters if p.grad is not None]
        grad = torch.cat(grads) if grads else torch.zeros(1, device=after.device)
        self.last_grad_norm = float(torch.linalg.vector_norm(grad))
        small_gradient = float(grad.abs().max()) <= self.tolerance_grad
        small_step = float(change.abs().max()) <= self.tolerance_change
        small_loss_change = len(observed)>1 and abs(observed[-1]-observed[0]) <= self.tolerance_change
        self.last_stop_reason = ('optimizer_tolerance' if self.last_inner_iterations == 0
                                 or small_gradient or small_step or small_loss_change else None)
        return result

    def state_dict(self):
        return dict(base=self.base.state_dict(), config=self.config,
            last_inner_iterations=self.last_inner_iterations, last_func_evals=self.last_func_evals,
            last_grad_norm=self.last_grad_norm, last_update_norm=self.last_update_norm,
            last_stop_reason=self.last_stop_reason)

    def load_state_dict(self, state):
        if state.get('config') != self.config:
            raise ValueError('L-BFGS checkpoint recipe differs')
        self.base.load_state_dict(state['base'])
        for key in ('last_inner_iterations','last_func_evals','last_grad_norm',
                    'last_update_norm','last_stop_reason'):
            setattr(self, key, state[key])
