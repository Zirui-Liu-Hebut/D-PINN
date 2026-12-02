"""Complete BRDR weighting and global scaling in functional PyTorch.

Independent implementation of Algorithm 1 of Chen, Howard and Stinis,
arXiv:2407.01613v2 / JCP 542 (2025), 114226. Checked against the authors'
ETPINN/SAweight.py at 9da6de4cff06e3b49ff381ce610abcddd2127828.

Conventions that matter for reproducibility:
* inputs are RAW squared residuals, before causal or component weights;
* weights multiply r**2 directly (the weights are not squared);
* the inverse decay mean combines all sampled residual elements;
* sparse updates retain point identities, global-step bias correction, and
  the author's interval cap of int(10 * pool_size / batch_size);
* each component is sum_batch(w * r**2) / full_pool_size, as in author code;
* compute loss/gradients with the OLD scale, update scale, then rescale the
  SAME gradients before passing them to the unchanged SOAP transformation.

The optimizer's causal/component weighting and clipping are outside this module.
Combining them with BRDR is a project adaptation, not an original BRDR result.
At zero learning rate or zero gradient norm, scaling is held unchanged: the
original quotient is undefined there. All-zero residual batches retain weights.
Nonfinite computations propagate NaNs and are rejected by assert_finite(); they
are not silently clamped to an arbitrary training scale.
"""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple

import numpy as np
import torch


class BRDRState(NamedTuple):
    weights: dict[str, Any]
    m4: dict[str, Any]
    last_seen: dict[str, Any]
    irdr: dict[str, Any]
    scale: Any
    step: Any


def init_brdr(pool_sizes: Mapping[str, int], dtype=torch.float32, device=None) -> BRDRState:
    """Create independent point histories for res, ics, bc_left and bc_right.

    Other scalar-residual component names are also supported. The coordinate
    banks must remain fixed for the lifetime of these histories.
    """
    if not pool_sizes:
        raise ValueError("BRDR requires at least one fixed point pool")
    if any(isinstance(n, bool) or int(n) != n or n <= 0 for n in pool_sizes.values()):
        raise ValueError("Every BRDR pool size must be a positive integer")
    return BRDRState(
        weights={k: torch.ones(int(n), dtype=dtype, device=device) for k, n in pool_sizes.items()},
        m4={k: torch.zeros(int(n), dtype=dtype, device=device) for k, n in pool_sizes.items()},
        last_seen={k: torch.zeros(int(n), dtype=torch.int64, device=device) for k, n in pool_sizes.items()},
        irdr={k: torch.zeros(int(n), dtype=dtype, device=device) for k, n in pool_sizes.items()},
        scale=torch.tensor(1.0, dtype=dtype, device=device),
        step=torch.tensor(0, dtype=torch.int64, device=device),
    )


def _check_layout(state, residual_sq, indices):
    if not residual_sq or set(residual_sq) != set(indices):
        raise ValueError("Residuals and indices must have identical nonempty component keys")
    for name, values in residual_sq.items():
        if name not in state.weights:
            raise ValueError(f"Unknown BRDR component: {name}")
        values_ndim = values.ndim if hasattr(values, "ndim") else np.ndim(values)
        ids_ndim = indices[name].ndim if hasattr(indices[name], "ndim") else np.ndim(indices[name])
        if values_ndim != 1 or ids_ndim != 1:
            raise ValueError("BRDR expects one-dimensional scalar-residual batches")
        if len(values) != len(indices[name]) or len(values) == 0:
            raise ValueError("Every sampled residual needs exactly one point ID")
        if len(values) > len(state.weights[name]):
            raise ValueError("Sample without replacement: batch cannot exceed its point pool")


def _numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def validate_batch(state, residual_sq, indices) -> None:
    """Optional host-side validation; use at execution/checkpoint boundaries.

    IDs must be unique within each component. Repeated indexed assignment would
    not implement the author's once-per-point history update.
    """
    _check_layout(state, residual_sq, indices)
    for name, values in residual_sq.items():
        values, ids = _numpy(values), _numpy(indices[name])
        if ids.dtype.kind not in "iu":
            raise ValueError("Point IDs must be integers")
        if np.any(ids < 0) or np.any(ids >= len(state.weights[name])):
            raise ValueError("BRDR point ID is outside its fixed pool")
        if np.unique(ids).size != ids.size:
            raise ValueError("BRDR point IDs must be sampled without replacement")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("BRDR requires finite nonnegative RAW squared residuals")


@torch.no_grad()
def update_point_weights(
    state: BRDRState,
    residual_sq: Mapping[str, Any],
    indices: Mapping[str, Any],
    *,
    beta_c: float = 0.999,
    beta_w: float = 0.999,
    eps: float = 1e-14,
    cap_intervals: bool = True,
) -> BRDRState:
    """Update selected point histories and point weights once per training step.

    The returned weights and histories are detached from network derivatives.
    Components not present in this batch retain their histories unchanged.
    """
    if not (0.0 < beta_c < 1.0 and 0.0 < beta_w < 1.0) or eps <= 0:
        raise ValueError("BRDR requires beta_c,beta_w in (0,1) and eps > 0")
    _check_layout(state, residual_sq, indices)
    step = state.step + 1
    moments, weights = dict(state.m4), dict(state.weights)
    seen, histories = dict(state.last_seen), dict(state.irdr)
    current_irdr, weight_decays = {}, {}
    dtype = state.scale.dtype
    device = state.scale.device
    bc = torch.as_tensor(beta_c, dtype=dtype, device=device)
    bw = torch.as_tensor(beta_w, dtype=dtype, device=device)
    correction = -torch.expm1(step.to(dtype) * torch.log(bc))
    sample_count = 0
    for name, raw in residual_sq.items():
        r2 = torch.as_tensor(raw, dtype=dtype, device=device).detach()
        ids = torch.as_tensor(indices[name], dtype=torch.int64, device=device)
        gap = step - state.last_seen[name][ids]
        if cap_intervals:
            interval_max = max(1, int(10 * len(state.weights[name]) / len(r2)))
            gap = torch.clamp(gap, max=interval_max)
        decay_c = torch.pow(bc, gap)
        weight_decays[name] = torch.pow(bw, gap)
        m4 = decay_c * state.m4[name][ids] + (1.0 - decay_c) * torch.square(r2)
        c = r2 / (torch.sqrt(m4 / correction) + eps)
        moments[name] = moments[name].clone()
        moments[name][ids] = m4
        histories[name] = histories[name].clone()
        histories[name][ids] = c
        seen[name] = seen[name].clone()
        seen[name][ids] = step
        current_irdr[name] = c
        sample_count += len(r2)

    mean_c = sum(torch.sum(c) for c in current_irdr.values()) / sample_count
    safe_mean = torch.where(mean_c == 0.0, torch.ones_like(mean_c), mean_c)
    for name, c in current_irdr.items():
        ids = torch.as_tensor(indices[name], dtype=torch.int64, device=device)
        old = state.weights[name][ids]
        reference = c / safe_mean
        updated = weight_decays[name] * old + (1.0 - weight_decays[name]) * reference
        # The all-zero case has no relative difficulty information (0/0).
        updated = torch.where(mean_c == 0.0, old, updated)
        weights[name] = weights[name].clone()
        weights[name][ids] = updated
    return BRDRState(weights, moments, seen, histories, state.scale.detach().clone(), step)


def weighted_components(
    state: BRDRState,
    residual_sq: Mapping[str, Any],
    indices: Mapping[str, Any],
) -> dict[str, Any]:
    """Return unscaled components with author batch/full-pool normalization.

    Apply the scale ONCE to the combined training loss, then call
    rescale_gradients with that scaled loss and its gradients. If the caller
    needs causal point weights, multiply them into residual_sq here only AFTER
    update_point_weights received the raw residuals.
    """
    _check_layout(state, residual_sq, indices)
    return {
        name: torch.sum(
            state.weights[name][torch.as_tensor(indices[name], dtype=torch.int64, device=state.scale.device)].detach()
            * torch.as_tensor(values, device=state.scale.device)
        ) / len(state.weights[name])
        for name, values in residual_sq.items()
    }


def _gradient_leaves(grads):
    if torch.is_tensor(grads):
        return [grads]
    if grads is None:
        return []
    if isinstance(grads, Mapping):
        return [g for v in grads.values() for g in _gradient_leaves(v)]
    if isinstance(grads, (list, tuple)):
        return [g for v in grads for g in _gradient_leaves(v)]
    raise TypeError("Gradients must be tensors in dict/list/tuple containers")


def _map_gradients(fn, grads):
    if torch.is_tensor(grads):
        return fn(grads)
    if grads is None:
        return None
    if isinstance(grads, Mapping):
        return {k: _map_gradients(fn, v) for k, v in grads.items()}
    if isinstance(grads, tuple):
        return tuple(_map_gradients(fn, v) for v in grads)
    if isinstance(grads, list):
        return [_map_gradients(fn, v) for v in grads]
    raise TypeError("Gradients must be tensors in dict/list/tuple containers")


def gradient_squared_norm(grads: Any):
    leaves = _gradient_leaves(grads)
    if not leaves:
        raise ValueError("BRDR scaling requires a nonempty gradient pytree")
    return sum(torch.sum(torch.square(g)) for g in leaves)


@torch.no_grad()
def rescale_gradients(
    state: BRDRState,
    scaled_total_loss: Any,
    grads: Any,
    learning_rate: Any,
) -> tuple[BRDRState, Any]:
    """Update global s and correct the current gradients before SOAP.

    For positive learning rate eta and nonzero gradient norm, implements
    s_new = (1-eta)*s_old + 2*s_old*L/||grad(L)||^2 and g_new=s_new/s_old*g.
    This is the original gradient-based scaling, not a SOAP stability theorem.
    SOAP preconditioning happens AFTER this call. The main arm disables the
    fixed global clip so it does not erase this scalar from SOAP's input.
    This does not imply that SOAP parameter updates scale linearly with s.
    """
    dtype = state.scale.dtype
    device = state.scale.device
    eta = torch.as_tensor(learning_rate, dtype=dtype, device=device)
    loss = torch.as_tensor(scaled_total_loss, dtype=dtype, device=device).detach()
    norm2 = gradient_squared_norm(grads).detach()
    old_scale = state.scale.detach()
    valid = (
        torch.isfinite(eta) & (eta >= 0.0) & (eta < 1.0)
        & torch.isfinite(loss) & (loss >= 0.0)
        & torch.isfinite(norm2) & (norm2 >= 0.0)
        & torch.isfinite(old_scale) & (old_scale > 0.0)
    )
    denominator = torch.where(norm2 > 0.0, norm2, torch.ones_like(norm2))
    proposed = (1.0 - eta) * old_scale + 2.0 * old_scale * loss / denominator
    proposed = torch.where((eta == 0.0) | (norm2 == 0.0), old_scale, proposed)
    valid = valid & torch.isfinite(proposed) & (proposed > 0.0)
    new_scale = torch.where(valid, proposed, torch.full_like(proposed, float("nan"))).detach()
    corrected = _map_gradients(lambda g: g.detach() * (new_scale / old_scale), grads)
    return state._replace(scale=new_scale), corrected


def assert_finite(state: BRDRState) -> None:
    """Fail visibly at an execution/checkpoint boundary on numerical failure."""
    for name, arrays in (("weights", state.weights), ("m4", state.m4), ("irdr", state.irdr)):
        for component, values in arrays.items():
            array = _numpy(values)
            if not np.all(np.isfinite(array)) or np.any(array < 0):
                raise FloatingPointError(f"Invalid BRDR {name} in {component}")
    if not np.isfinite(float(state.scale)) or float(state.scale) <= 0:
        raise FloatingPointError("BRDR global scale is nonfinite or nonpositive")
