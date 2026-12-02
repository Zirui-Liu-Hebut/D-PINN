"""Published mechanisms under the predeclared E7 common minibatch protocol.

Architectures and optimizers belong to the engine. Policies own only their
documented weighting/sampling mechanism. No policy receives reference values.
"""
from __future__ import annotations

import copy
import math
from typing import Mapping

import numpy as np
import torch
from scipy.spatial import cKDTree

from brdr import init_brdr, update_point_weights, rescale_gradients


def _clone(value, device=None):
    if torch.is_tensor(value):
        return value.detach().to(device or 'cpu').clone()
    if isinstance(value, dict):
        return {k: _clone(v, device) for k, v in value.items()}
    if isinstance(value, tuple) and hasattr(value, '_fields'):
        return type(value)(*[_clone(v, device) for v in value])
    if isinstance(value, tuple):
        return tuple(_clone(v, device) for v in value)
    if isinstance(value, list):
        return [_clone(v, device) for v in value]
    return copy.deepcopy(value)


def _finite(values, label, nonnegative=True):
    if not bool(torch.isfinite(values).all()) or (nonnegative and bool((values < 0).any())):
        raise FloatingPointError(f'{label} contains invalid values')


def _positive(value, label, integer=False):
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f'{label} must be positive and finite')
    if integer and int(value) != value:
        raise ValueError(f'{label} must be an integer')
    return int(value) if integer else float(value)


def _charge(engine, key, amount=1):
    engine.cost[key] = engine.cost.get(key, 0) + int(amount)


def _means(values, bins, n, fallback=None):
    values = values.reshape(-1)
    bins = bins.to(values.device)
    sums = values.new_zeros(n).scatter_add(0, bins, values)
    counts = torch.bincount(bins, minlength=n).to(values.dtype)
    means = sums / counts.clamp_min(1)
    if fallback is not None:
        means = torch.where(counts > 0, means, fallback.to(means))
    return means, sums, counts


def _bins(points, engine, n):
    return (((points[:, 0] - engine.t_min) / (engine.t_max - engine.t_min)) * n).long().clamp(0, n - 1)


def _quotas(probabilities, total):
    p = probabilities.detach().cpu().double()
    _finite(p, 'allocation scores')
    if float(p.sum()) == 0:
        p = torch.ones_like(p)
    exact = p / p.sum() * int(total)
    result = exact.floor().long()
    order = sorted(range(len(p)), key=lambda j: (-float(exact[j] - result[j]), j))
    for j in order[:int(total - result.sum())]:
        result[j] += 1
    return result


def _draw(ids, count, generator):
    ids = ids.detach().cpu()
    if count == 0:
        return torch.empty(0, dtype=torch.long)
    if len(ids) == 0:
        raise ValueError('Cannot sample from an empty temporal bin')
    if count <= len(ids):
        return ids[torch.randperm(len(ids), generator=generator)[:count]]
    # This explicit finite-bank adaptation is used only by TCAS, never BRDR.
    return ids[torch.randint(len(ids), (count,), generator=generator)]


def residual_scores(engine, points, chunk=1024):
    values = []
    for part in points.split(int(chunk)):
        engine.check_deadline()
        engine.charge_candidate_points(len(part))
        r = engine.residual(part.to(engine.device), create_graph=False).detach().reshape(-1).cpu().double()
        _finite(r, 'candidate residual', nonnegative=False)
        values.append(r)
    return torch.cat(values) if values else torch.empty(0, dtype=torch.float64)


def uniform_points(engine, count, lo=None, hi=None):
    points = torch.rand((int(count), 2), generator=engine.policy_generator, dtype=torch.float64)
    lo, hi = (engine.t_min if lo is None else lo), (engine.t_max if hi is None else hi)
    points[:, 0] = lo + (hi - lo) * points[:, 0]
    points[:, 1] = engine.x_min + (engine.x_max - engine.x_min) * points[:, 1]
    return points.to(device=engine.device, dtype=engine.point_bank.dtype)


def distribution_probabilities(residual, k=1., c=1.):
    """RAD/RAR-D: |r|**k / mean(|r|**k) + c; explicit zero-information case."""
    if not math.isfinite(k) or k <= 0 or not math.isfinite(c) or c < 0:
        raise ValueError('Residual-adaptive sampling requires k>0 and c>=0')
    r = residual.detach().cpu().double().abs()
    _finite(r, 'sampling residual')
    if not len(r):
        raise ValueError('Candidate population is empty')
    maximum = float(r.max())
    if maximum == 0:
        return torch.full_like(r, 1 / len(r)), 'all_zero_residual_uniform'
    scaled = (r / maximum).pow(k)
    score = scaled / scaled.mean() + c
    return score / score.sum(), None


def clipped_probabilities(residual, clip_ratio=100.):
    r = residual.detach().cpu().double().abs()
    _finite(r, 'D candidate residual')
    if not len(r) or not math.isfinite(clip_ratio) or clip_ratio < 1:
        raise ValueError('Invalid clipped-residual distribution')
    maximum = float(r.max())
    scaled = (r / maximum).square() if maximum else torch.zeros_like(r)
    median = float(torch.quantile(scaled, .5))
    if median == 0:
        # Eq.15 degenerates to all zeros. This convention is always reported.
        reason = 'all_zero_residual_uniform' if maximum == 0 else 'zero_median_clipping_uniform'
        return torch.full_like(r, 1 / len(r)), reason
    score = scaled.clamp(min=median, max=min(1., clip_ratio * median))
    return score / score.sum(), None


def _weighted_draw(probability, count, generator):
    if count > int((probability > 0).sum()):
        raise ValueError('Not enough positive-probability candidates for unique sampling')
    return torch.multinomial(probability, int(count), replacement=False, generator=generator)


def transfer_history(old_points, new_points, fields, current_step, neighbours=None,
                     power=1., chunk=64, deadline=None):
    """Chunked IDW. None means all donors; finite k means nearest-k donors.

    Sparse BRDR timestamps use floored convex donor means. That is a declared
    minibatch adaptation, not an exact observation history for new points.
    """
    old = old_points.detach().cpu().double().numpy()
    new = new_points.detach().cpu().double().numpy()
    if not len(old) or old.ndim != 2 or new.ndim != 2 or old.shape[1] != new.shape[1]:
        raise ValueError('Invalid IDW coordinates')
    if not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError('Nonfinite IDW coordinates')
    names = tuple(fields)
    source = np.column_stack([fields[name].detach().cpu().double().numpy() for name in names])
    if source.shape[0] != len(old) or not np.isfinite(source).all() or (source < 0).any():
        raise ValueError('Invalid BRDR histories for IDW')
    if 'last_seen' in names and (source[:, names.index('last_seen')] > current_step).any():
        raise ValueError('BRDR history timestamp is in the future')
    _positive(power, 'IDW power')
    chunk = _positive(chunk, 'IDW chunk', integer=True)
    k = len(old) if neighbours is None else min(len(old), _positive(neighbours, 'IDW neighbours', integer=True))
    tree = None if neighbours is None else cKDTree(old)
    output = np.empty((len(new), len(names)), dtype=np.float64)
    for start in range(0, len(new), chunk):
        if deadline is not None:
            deadline()
        part = new[start:start + chunk]
        if tree is None:
            distances = np.linalg.norm(part[:, None, :] - old[None, :, :], axis=-1)
            indices = np.broadcast_to(np.arange(len(old)), distances.shape)
        else:
            distances, indices = tree.query(part, k=k, workers=1)
            distances, indices = distances.reshape(len(part), k), indices.reshape(len(part), k)
        exact = distances == 0
        safe = np.maximum(distances, np.finfo(float).tiny)
        coefficients = (safe.min(axis=1, keepdims=True) / safe) ** power
        matched = exact.any(axis=1)
        coefficients[matched] = exact[matched]
        coefficients /= coefficients.sum(axis=1, keepdims=True)
        output[start:start + len(part)] = np.einsum('nk,nkf->nf', coefficients, source[indices])
    if 'last_seen' in names and len(new):
        j = names.index('last_seen')
        times = output[:, j]
        nearest = np.rint(times)
        tolerance = 8 * np.finfo(float).eps * np.maximum(1, np.abs(times))
        output[:, j] = np.floor(np.clip(np.where(np.abs(times - nearest) <= tolerance, nearest, times), 0, current_step))
    return {name: torch.as_tensor(output[:, j].copy(), dtype=fields[name].dtype,
                                  device=fields[name].device) for j, name in enumerate(names)}


class Policy:
    def __init__(self, method, engine):
        self.method = method
        self.config = copy.deepcopy(engine.cfg.get('policy', {}))
        self.paper_recipe = str(engine.cfg.get('method', method)).startswith('paper_')
        self.device = engine.device
        self.stats = {}

    def loss_for_lbfgs(self, engine, raw, points, ids):
        """Evaluate a fixed objective; a closure must not advance policy state."""
        return engine.base_loss(raw, points)

    def refresh_for_phase(self, engine):
        """Only sampling policies have an explicit phase-boundary refresh."""
        return None

    def state_dict(self):
        return {'method': self.method, 'config': copy.deepcopy(self.config), 'stats': copy.deepcopy(self.stats)}

    def load_state_dict(self, state):
        if state['method'] != self.method or state['config'] != self.config:
            raise ValueError('Policy checkpoint does not match its method/configuration')
        self.stats = copy.deepcopy(state['stats'])

    def diagnostics(self):
        return {'method': self.method, **copy.deepcopy(self.stats)}


class BRDRPolicy(Policy):
    def __init__(self, method, engine):
        super().__init__(method, engine)
        self.state = None
        self.beta_c = float(self.config.get('beta_c', .999))
        self.beta_w = float(self.config.get('beta_w', .999))
        self.eps = float(self.config.get('eps', 1e-14))
        self.loss_normalization = self.config.get('loss_normalization',
            'author_full_pool' if self.paper_recipe else 'sample_mean_common_protocol')
        if self.loss_normalization not in ('author_full_pool', 'sample_mean_common_protocol'):
            raise ValueError('Unknown BRDR loss normalization')
        if not 0 < self.beta_c < 1 or not 0 < self.beta_w < 1 or self.eps <= 0:
            raise ValueError('Invalid BRDR smoothing/epsilon')

    def _ensure(self, engine):
        sizes = {'res': len(engine.point_bank), **{k: len(v) for k, v in engine.condition_ids.items()}}
        sizes = {k: n for k, n in sizes.items() if n > 0 and engine.loss_coefficient(k) != 0}
        if self.state is None:
            self.state = init_brdr(sizes, dtype=engine.point_bank.dtype, device=engine.device)
        if set(self.state.weights) != set(sizes) or any(len(self.state.weights[k]) != n for k, n in sizes.items()):
            raise ValueError('BRDR point population changed without a history transfer')

    def before_step(self, engine):
        self._ensure(engine)

    def loss(self, engine, raw, points, ids):
        self._ensure(engine)
        active = {k: v for k, v in raw.items() if k in self.state.weights and v.numel()}
        active_ids = {k: ids[k] for k in active}
        self.state = update_point_weights(self.state, active, active_ids, beta_c=self.beta_c,
                                         beta_w=self.beta_w, eps=self.eps)
        return self.loss_for_lbfgs(engine, raw, points, ids)

    def loss_for_lbfgs(self, engine, raw, points, ids):
        if self.state is None:
            raise RuntimeError('Initialize BRDR at the phase boundary before an L-BFGS closure')
        objective = engine.objective_raw(raw, points)
        terms = []
        for k, values in objective.items():
            if k not in self.state.weights or not values.numel() or engine.loss_coefficient(k) == 0:
                continue
            weighted = self.state.weights[k][ids[k]].detach() * values.reshape(-1)
            term = (weighted.sum() / len(self.state.weights[k])
                    if self.loss_normalization == 'author_full_pool' else weighted.mean())
            terms.append(engine.loss_coefficient(k) * term)
        if not terms:
            raise ValueError('BRDR requires an active loss component')
        loss = sum(terms)
        return self.state.scale * loss

    def after_backward(self, engine, loss):
        parameters = tuple(engine.parameters)
        self.state, gradients = rescale_gradients(self.state, loss,
                [p.grad for p in parameters], engine.optimizer.current_lr)
        for parameter, gradient in zip(parameters, gradients):
            parameter.grad = gradient
        _finite(self.state.scale, 'BRDR scale')
        if float(self.state.scale) <= 0:
            raise FloatingPointError('BRDR global scale is not positive')
        self.stats['global_scale'] = float(self.state.scale)

    def state_dict(self):
        return {**super().state_dict(), 'brdr': _clone(self.state)}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.state = _clone(state['brdr'], self.device)


class DPolicy(BRDRPolicy):
    """D local/reference plus explicitly named single-mechanism ablations."""
    def __init__(self, method, engine):
        super().__init__(method, engine)
        if float(self.config.get('idw_power', 1.)) != 1.:
            raise ValueError('This declared D adaptation supports inverse-distance power 1 only')
        self.interval = _positive(self.config.get('refresh_interval', 100), 'refresh interval', True)
        self.fraction = float(self.config.get('replace_fraction', .2))
        if not 0 < self.fraction <= 1:
            raise ValueError('D replacement fraction must be in (0,1]')
        self.multiplier = _positive(self.config.get('candidate_multiplier', 1.), 'candidate multiplier')
        self.clip_ratio = float(self.config.get('clip_ratio', 100.))
        if self.clip_ratio < 1 or not math.isfinite(self.clip_ratio):
            raise ValueError('D clip ratio must be finite and >=1')
        self.neighbours = _positive(self.config.get('neighbours', self.config.get('neighbors', 8)), 'neighbours', True)
        self.last_refresh = None
        self.weighted = method != 'd_sampling_only'
        self.global_scope = method in ('d_reference', 'd_global_knn')
        self.all_donors = method in ('d_reference', 'd_window_allpoint')
        self.stats.update(refresh_count=0, degenerate_distribution_events=[], active_points=len(engine.point_bank),
                          normalization='sample_mean_common_protocol',
                          history_transfer='floor_idw_mean_timestamp_minibatch_adaptation')

    def before_step(self, engine):
        if self.weighted:
            self._ensure(engine)
        step = int(engine.model_step)
        if step <= 0 or step % self.interval or self.last_refresh == step:
            return
        if self.global_scope:
            groups = [(torch.arange(len(engine.point_bank), device=engine.device), engine.t_min, engine.t_max)]
        else:
            groups = []
            for j, (lo, hi) in enumerate(zip(engine.windows[:-1], engine.windows[1:])):
                mask = (engine.point_bank[:, 0] >= lo) & ((engine.point_bank[:, 0] <= hi) if j == len(engine.windows) - 2 else (engine.point_bank[:, 0] < hi))
                groups.append((torch.where(mask)[0], float(lo), float(hi)))
        plans = []
        for old_ids, lo, hi in groups:
            n = len(old_ids)
            replace = int(math.floor(n * self.fraction))
            if replace < 1:
                raise ValueError('D replacement fraction produces zero updates in a population')
            candidate_count = max(replace, int(math.ceil(n * self.multiplier)))
            candidates = uniform_points(engine, candidate_count, lo, hi)
            if self.method == 'd_uniform':
                probability = torch.full((candidate_count,), 1 / candidate_count, dtype=torch.float64)
                reason = None
            else:
                residual = residual_scores(engine, candidates, self.config.get('scan_chunk', 1024))
                probability, reason = clipped_probabilities(residual, self.clip_ratio)
            if reason:
                self.stats['degenerate_distribution_events'].append({'step': step, 'reason': reason})
            new = candidates[_weighted_draw(probability, replace, engine.policy_generator).to(engine.device)]
            drop = old_ids[torch.randperm(n, generator=engine.policy_generator)[:replace].to(engine.device)]
            transferred = None
            if self.weighted:
                if self.method == 'd_reset_history':
                    transferred = {k: torch.zeros_like(getattr(self.state, k)['res'][drop]) for k in ('weights', 'm4', 'irdr', 'last_seen')}
                    transferred['weights'].fill_(1.)
                    transferred['last_seen'].fill_(int(self.state.step))
                else:
                    transferred = transfer_history(engine.point_bank[old_ids], new,
                        {k: getattr(self.state, k)['res'][old_ids] for k in ('weights', 'm4', 'irdr', 'last_seen')},
                        current_step=int(self.state.step), neighbours=None if self.all_donors else self.neighbours,
                        chunk=self.config.get('idw_chunk', 64), deadline=engine.check_deadline)
                _charge(engine, 'history_interpolated_points', replace if self.method != 'd_reset_history' else 0)
            plans.append((drop, new, transferred))
        # No model update may observe a partially prepared refresh.
        engine.check_deadline()
        for drop, new, transferred in plans:
            engine.replace_points(drop, new)
            if transferred is not None:
                fields = {}
                for key, value in transferred.items():
                    collection = dict(getattr(self.state, key))
                    collection['res'] = collection['res'].clone()
                    collection['res'][drop] = value
                    fields[key] = collection
                self.state = self.state._replace(**fields)
        self.last_refresh = step
        self.stats['refresh_count'] += 1
        self.stats['last_refresh_step'] = step
        self.stats['last_replaced_points'] = sum(len(p[0]) for p in plans)

    def loss(self, engine, raw, points, ids):
        return super().loss(engine, raw, points, ids) if self.weighted else engine.base_loss(raw, points)

    def loss_for_lbfgs(self, engine, raw, points, ids):
        return (super().loss_for_lbfgs(engine, raw, points, ids)
                if self.weighted else engine.base_loss(raw, points))

    def after_backward(self, engine, loss):
        if self.weighted:
            super().after_backward(engine, loss)

    def state_dict(self):
        return {**super().state_dict(), 'last_refresh': self.last_refresh}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.last_refresh = state['last_refresh']


class DistributionPolicy(Policy):
    def __init__(self, method, engine):
        super().__init__(method, engine)
        self.interval = _positive(self.config.get('refresh_interval', 1000), 'refresh interval', True)
        self.k, self.c = float(self.config.get('k', 1.)), float(self.config.get('c', 1.))
        self.refresh_via_phases = bool(self.config.get('refresh_via_phases', self.paper_recipe))
        distribution_probabilities(torch.ones(2), self.k, self.c)
        self.initial = int(self.config.get('initial_points', len(engine.point_bank)))
        full_batch = bool(engine.cfg.get('full_batch', False) or self.paper_recipe)
        if len(engine.point_bank) != self.initial or (not full_batch and self.initial < engine.batch_size):
            raise ValueError('RAR/RAD initial population must equal engine bank and fit fixed batch')
        self.maximum = int(self.config.get('n_max', self.initial * 2))
        self.add = _positive(self.config.get('add_points', max(1, self.initial // 10)), 'added points', True)
        if self.maximum < self.initial:
            raise ValueError('RAR-D maximum capacity is below initial capacity')
        self.last_refresh = None
        self.stats.update(refresh_count=0, active_points=self.initial, initial_points=self.initial,
                          cumulative_unique_points=self.initial, degenerate_distribution_events=[])

    def before_step(self, engine):
        if self.refresh_via_phases:
            return
        step = int(engine.model_step)
        if step <= 0 or step % self.interval or self.last_refresh == step:
            return
        self.refresh_for_phase(engine)

    def refresh_for_phase(self, engine):
        step = int(engine.model_step)
        if self.last_refresh == step:
            return
        count = len(engine.point_bank) if self.method == 'rad' else min(self.add, self.maximum - len(engine.point_bank))
        if count <= 0:
            self.stats['capacity_reached'] = True
            self.last_refresh = step
            return
        n_candidate = max(count, int(self.config.get('candidate_points', 4 * self.initial)))
        candidates = uniform_points(engine, n_candidate)
        r = residual_scores(engine, candidates, self.config.get('scan_chunk', 1024))
        p, reason = distribution_probabilities(r, self.k, self.c)
        if reason:
            self.stats['degenerate_distribution_events'].append({'step': step, 'reason': reason})
        selected = candidates[_weighted_draw(p, count, engine.policy_generator).to(engine.device)]
        engine.check_deadline()
        if self.method == 'rad':
            engine.replace_points(torch.arange(len(engine.point_bank), device=engine.device), selected)
        else:
            engine.append_points(selected)
        self.last_refresh = step
        self.stats.update(refresh_count=self.stats['refresh_count'] + 1, active_points=len(engine.point_bank),
                          cumulative_unique_points=self.stats['cumulative_unique_points'] + count,
                          last_refresh_step=step)

    def state_dict(self):
        return {**super().state_dict(), 'last_refresh': self.last_refresh}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.last_refresh = state['last_refresh']


class RBAPolicy(Policy):
    def __init__(self, method, engine):
        super().__init__(method, engine)
        self.gamma = float(self.config.get('gamma', .999))
        self.eta = _positive(self.config.get('eta', .001), 'RBA eta')
        self.init_mode = int(self.config.get('init_mode', 1))
        if not 0 <= self.gamma < 1 or self.init_mode not in (1, 2):
            raise ValueError('Invalid RBA initialization/decay')
        initial_weight = float(self.config.get('initial_weight', 0.))
        if not math.isfinite(initial_weight) or initial_weight < 0:
            raise ValueError('RBA initial weight must be finite and nonnegative')
        self.weights = torch.full((len(engine.point_bank),), initial_weight,
                                  device=engine.device, dtype=engine.point_bank.dtype)
        self.original_ids = engine.point_ids.detach().cpu().clone()
        self.updates = 0
        self.stats['sparse_rule'] = ('full_population_once_per_update; global_max_normalization' if self.paper_recipe
                                     else 'sampled_point_once_per_visit; batch_max_normalization')

    def before_step(self, engine):
        if not torch.equal(self.original_ids, engine.point_ids.detach().cpu()):
            raise ValueError('RBA fixed-point weights cannot silently follow resampled points')

    def loss(self, engine, raw, points, ids):
        r = raw['res'].detach().reshape(-1).sqrt()
        _finite(r, 'RBA residual')
        maximum = r.max()
        increment = torch.zeros_like(r) if float(maximum) == 0 else r / maximum
        eta = 1. if self.init_mode == 2 and self.updates == 0 else self.eta
        self.weights[ids['res']] = self.gamma * self.weights[ids['res']] + eta * increment
        self.updates += 1
        return self.loss_for_lbfgs(engine, raw, points, ids)

    def loss_for_lbfgs(self, engine, raw, points, ids):
        objective = dict(engine.objective_raw(raw, points))
        objective['res'] = objective['res'].reshape(-1) * self.weights[ids['res']].detach().square()
        return sum(engine.loss_coefficient(k) * value.mean() for k, value in objective.items()
                   if value.numel() and engine.loss_coefficient(k) != 0)

    def state_dict(self):
        return {**super().state_dict(), 'weights': _clone(self.weights), 'original_ids': _clone(self.original_ids), 'updates': self.updates}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.weights = _clone(state['weights'], self.device)
        self.original_ids = _clone(state['original_ids'])
        self.updates = int(state['updates'])


class SAPolicy(Policy):
    def __init__(self, method, engine):
        super().__init__(method, engine)
        self.original_ids = engine.point_ids.detach().cpu().clone()
        self.alpha = {}
        for key, n in (('res', len(engine.point_bank)), ('ics', len(engine.condition_ids['ics']))):
            bounds = self.config.get('alpha_res_init' if key == 'res' else 'alpha_ic_init', (0., 1.))
            if len(bounds) != 2 or not all(math.isfinite(float(v)) for v in bounds) or not 0 <= bounds[0] < bounds[1]:
                raise ValueError('SA mask initialization requires finite 0 <= low < high')
            draw = torch.rand(n, generator=engine.policy_generator, dtype=engine.point_bank.dtype).to(engine.device)
            self.alpha[key] = torch.nn.Parameter(draw * (float(bounds[1]) - float(bounds[0])) + float(bounds[0]))
        self.lr = _positive(self.config.get('alpha_lr', .005), 'SA alpha learning rate')
        cap = self.config.get('alpha_max', None if self.paper_recipe else 10000.)
        self.cap = None if cap is None else _positive(cap, 'SA alpha cap')
        self.optimizer = torch.optim.Adam(list(self.alpha.values()), lr=self.lr,
            betas=tuple(self.config.get('alpha_betas', (.9, .999))), eps=self.config.get('alpha_eps', 1e-8))
        self.pending = None
        self.stats.update(alpha_updates=0, alpha_cap_hits=0, fixed_point_masks=True)

    def before_step(self, engine):
        if not torch.equal(self.original_ids, engine.point_ids.detach().cpu()):
            raise ValueError('SA fixed-point mask and Adam history cannot silently follow new coordinates')

    def loss(self, engine, raw, points, ids):
        if self.pending is not None:
            raise RuntimeError('SA previous alpha update has not completed')
        objective = engine.objective_raw(raw, points)
        self.pending = {}
        terms = []
        for key, value in objective.items():
            coefficient = engine.loss_coefficient(key)
            if not value.numel() or coefficient == 0:
                continue
            if key in self.alpha:
                selected = ids[key]
                terms.append(coefficient * (self.alpha[key][selected].detach().square() * value.reshape(-1)).mean())
                self.pending[key] = (selected.detach().clone(), value.detach().reshape(-1).clone(),
                                     torch.as_tensor(coefficient).detach().clone())
            else:
                terms.append(coefficient * value.mean())
        return sum(terms)

    def loss_for_lbfgs(self, engine, raw, points, ids):
        if self.pending is not None:
            raise RuntimeError('Finish the SA simultaneous update before entering L-BFGS')
        terms = []
        for key, value in engine.objective_raw(raw, points).items():
            coefficient = engine.loss_coefficient(key)
            if not value.numel() or coefficient == 0:
                continue
            if key in self.alpha:
                value = self.alpha[key][ids[key]].detach().square() * value.reshape(-1)
            terms.append(coefficient * value.mean())
        return sum(terms)

    def after_step(self, engine):
        if self.pending is None:
            return
        self.optimizer.zero_grad(set_to_none=True)
        objective = sum(coefficient.to(self.device) * (self.alpha[key][selected].square() * residual).mean()
                        for key, (selected, residual, coefficient) in self.pending.items())
        (-objective).backward()
        _charge(engine, 'attention_backwards')
        self.optimizer.step()
        _charge(engine, 'attention_optimizer_steps')
        with torch.no_grad():
            for alpha in self.alpha.values():
                _finite(alpha, 'SA alpha before cap')
                if self.cap is not None:
                    self.stats['alpha_cap_hits'] += int((alpha > self.cap).sum())
                    alpha.clamp_(0, self.cap)
        self.pending = None
        self.stats['alpha_updates'] += 1

    def state_dict(self):
        if self.pending is not None:
            raise RuntimeError('Cannot checkpoint SA in the middle of its simultaneous update')
        return {**super().state_dict(), 'alpha': _clone(self.alpha), 'optimizer': _clone(self.optimizer.state_dict()),
                'original_ids': _clone(self.original_ids)}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for key, value in state['alpha'].items():
            if self.alpha[key].shape != value.shape:
                raise ValueError('SA mask shape mismatch')
            self.alpha[key].data.copy_(value.to(self.device))
        self.optimizer.load_state_dict(state['optimizer'])
        self.original_ids = _clone(state['original_ids'])
        self.pending = None


class GPINNPolicy(Policy):
    def __init__(self, method, engine):
        super().__init__(method, engine)
        default_weight = 1e-4 if self.paper_recipe else .01
        self.weight_t = float(self.config.get('gradient_weight_t', self.config.get('gradient_weight', default_weight)))
        self.weight_x = float(self.config.get('gradient_weight_x', self.config.get('gradient_weight', default_weight)))
        if min(self.weight_t, self.weight_x) < 0 or not all(map(math.isfinite, (self.weight_t, self.weight_x))):
            raise ValueError('gPINN derivative coefficients must be finite nonnegative')
        self.stats['gradient_coordinates'] = 'physical_t_x'

    def loss(self, engine, raw, points, ids):
        residual, coordinates = engine.last_residual, engine.last_coords
        if not residual.requires_grad or not coordinates.requires_grad or len(residual) != len(points):
            raise RuntimeError('gPINN requires the current signed residual and its original differentiable coordinates')
        derivative = torch.autograd.grad(residual.sum(), coordinates, create_graph=True, retain_graph=True)[0]
        _finite(derivative, 'gPINN residual derivatives', nonnegative=False)
        _charge(engine, 'residual_gradient_evals', len(points))
        _charge(engine, 'coordinate_backward_calls')
        return (engine.base_loss(raw, points) + self.weight_t * derivative[:, 0].square().mean()
                + self.weight_x * derivative[:, 1].square().mean())

    def loss_for_lbfgs(self, engine, raw, points, ids):
        # Higher derivatives must be rebuilt on every closure; only work counters change.
        return self.loss(engine, raw, points, ids)


class CausalPolicy(Policy):
    def __init__(self, method, engine):
        super().__init__(method, engine)
        self.nbins = _positive(self.config.get('temporal_bins', 16), 'temporal bins', True)
        self.interval = _positive(self.config.get('refresh_interval', 1000 if method == 'tcas' else 500), 'refresh interval', True)
        self.epsilons = tuple(float(x) for x in self.config.get('epsilon_schedule', (.01, .1, 1., 10., 100.)))
        if not self.epsilons or any(not math.isfinite(x) or x <= 0 for x in self.epsilons):
            raise ValueError('Invalid causal epsilon schedule')
        self.stage_steps = _positive(self.config.get('stage_steps', 10000), 'causal stage steps', True)
        self.threshold = float(self.config.get('convergence_threshold', .99))
        if not 0 < self.threshold < 1:
            raise ValueError('Causal convergence threshold must be in (0,1)')
        self.epsilon_index, self.stage_start = 0, 0
        self.last_refresh = None
        self.selected_ids, self.base_ids, self.base_counts = None, None, None
        self.bin_loss = torch.zeros(self.nbins)
        self.weights = torch.ones(self.nbins)
        self.original_ids = engine.point_ids.detach().cpu().clone()
        self.bank_bins = _bins(engine.point_bank, engine, self.nbins).cpu()
        if (torch.bincount(self.bank_bins, minlength=self.nbins) == 0).any():
            raise ValueError('Causal temporal bins must all contain bank points')
        self.adaptive_fraction = float(self.config.get('adaptive_fraction', .5))
        self.candidate_ratio = float(self.config.get('candidate_ratio', .4))
        self.p = float(self.config.get('p_initial', 1.))
        self.beta1, self.beta2 = float(self.config.get('beta1', .05)), float(self.config.get('beta2', .05))
        self.kappa = float(self.config.get('kappa', .9))
        if (not all(math.isfinite(v) for v in (self.p, self.beta1, self.beta2, self.kappa))
            or not 0 < self.adaptive_fraction < 1 or not 0 < self.candidate_ratio <= 1 or self.p < 0
            or not 0 < self.beta1 < 1 or self.beta2 <= 0 or not .5 <= self.kappa < 1):
            raise ValueError('Invalid Causal AS parameters')
        self.stats.update(refresh_count=0, zero_score_uniform_events=0,
                          loss_normalization='sample_mean_common_protocol', finite_bank_replacement_draws=0)

    @property
    def epsilon(self):
        return self.epsilons[self.epsilon_index]

    def _weights(self, loss):
        _finite(loss, 'temporal residual loss')
        prefix = torch.cumsum(loss.detach().double(), 0) - loss.detach().double()
        return torch.exp(-self.epsilon * prefix).to(loss)

    def before_step(self, engine):
        if not torch.equal(self.original_ids, engine.point_ids.detach().cpu()):
            raise ValueError('Causal finite-bank policy cannot silently follow a replaced bank')
        step = int(engine.model_step)
        if self.last_refresh is not None and step - self.last_refresh < self.interval:
            return
        if self.method == 'tcas':
            residual = residual_scores(engine, engine.point_bank, self.config.get('scan_chunk', 1024)).square()
            self.bin_loss = _means(residual, self.bank_bins, self.nbins)[0]
            self.weights = self._weights(self.bin_loss)
            scores = self.weights * self.bin_loss
            if float(scores.sum()) == 0:
                self.stats['zero_score_uniform_events'] += 1
            counts = _quotas(scores, engine.batch_size)
            groups = []
            for i, n in enumerate(counts):
                pool = torch.where(self.bank_bins == i)[0]
                self.stats['finite_bank_replacement_draws'] += int(int(n) > len(pool))
                groups.append(_draw(pool, int(n), engine.policy_generator))
            self.selected_ids = torch.cat(groups)
        else:
            self._refresh_as(engine)
        self.last_refresh = step
        self.stats['refresh_count'] += 1

    def _refresh_as(self, engine):
        adaptive = max(1, int(round(engine.batch_size * self.adaptive_fraction)))
        base = engine.batch_size - adaptive
        if base < self.nbins:
            raise ValueError('Causal AS base batch must cover every temporal bin')
        if self.base_ids is None:
            counts = _quotas(torch.ones(self.nbins), base)
            groups = []
            for i, n in enumerate(counts):
                pool = torch.where(self.bank_bins == i)[0]
                if int(n) > len(pool):
                    raise ValueError('Causal AS base population must have unique point IDs')
                groups.append(_draw(pool, int(n), engine.policy_generator))
            self.base_ids, self.base_counts = torch.cat(groups), counts.double()
        current = self.base_ids if self.selected_ids is None else self.selected_ids
        residual = residual_scores(engine, engine.point_bank[current.to(engine.device)], self.config.get('scan_chunk', 1024)).square()
        sums = _means(residual, self.bank_bins[current], self.nbins)[1]
        times = engine.bc_left_points[:, 0]
        boundary = engine.boundary_squared(times)
        boundary_bins = _bins(engine.bc_left_points, engine, self.nbins)
        boundary_loss = .5 * sum(_means(boundary[k].detach().reshape(-1), boundary_bins, self.nbins)[0]
                                     for k in ('bc_left', 'bc_right'))
        self.bin_loss = sums / self.base_counts + boundary_loss.cpu().double()
        self.weights = self._weights(self.bin_loss)
        if self.selected_ids is not None:
            old_adaptive = self.selected_ids[len(self.base_ids):]
            average_time = float(engine.point_bank[old_adaptive.to(engine.device), 0].mean())
            failing = torch.where(self.weights < self.kappa)[0]
            frontier = (engine.t_min + (int(failing[0]) + .5) * (engine.t_max - engine.t_min) / self.nbins
                        if len(failing) else engine.t_max)
            ratio = (average_time - engine.t_min) / (frontier - engine.t_min)
            self.p *= 1 + self.beta1 * math.tanh(self.beta2 * (ratio - 1))
            if not math.isfinite(self.p):
                raise FloatingPointError('Causal AS TADU exponent is nonfinite')
        eligible = torch.ones(len(self.bank_bins), dtype=torch.bool)
        eligible[self.base_ids] = False
        pool = torch.where(eligible)[0]
        if len(pool) < adaptive:
            raise ValueError('Causal AS bank cannot fit disjoint base/adaptive sets')
        count = min(len(pool), max(adaptive, math.ceil(adaptive / self.candidate_ratio)))
        candidates = pool[torch.randperm(len(pool), generator=engine.policy_generator)[:count]]
        residual = residual_scores(engine, engine.point_bank[candidates.to(engine.device)], self.config.get('scan_chunk', 1024)).square()
        prefix = torch.cumsum(self.bin_loss.double(), 0) - self.bin_loss.double()
        # Zero residual has exactly zero weighted score, even when causal
        # weights differ. Do not replace it by a tiny positive pseudo-score.
        score = torch.where(residual > 0, residual.double().log(),
                            torch.full_like(residual.double(), -math.inf)) - self.p * self.epsilon * prefix[self.bank_bins[candidates]]
        if not bool((residual > 0).any()):
            self.stats['zero_score_uniform_events'] += 1
        self.selected_ids = torch.cat((self.base_ids, candidates[torch.argsort(score, descending=True, stable=True)[:adaptive]]))

    def sample(self, engine, action='joint', allocation=None):
        if action != 'joint' or allocation is not None:
            raise ValueError('Causal baseline owns full-domain sampling and cannot also use window allocation')
        if self.selected_ids is None:
            raise RuntimeError('before_step must prepare causal sampling')
        ids = self.selected_ids.to(engine.device)
        return engine.point_bank[ids], {'res': ids, **engine.condition_ids}

    def loss(self, engine, raw, points, ids):
        bins = _bins(points, engine, self.nbins)
        means, sums, counts = _means(raw['res'].reshape(-1), bins, self.nbins, self.bin_loss)
        boundary_bins = _bins(engine.bc_left_points, engine, self.nbins)
        if self.method == 'causal_as':
            boundary = .5 * sum(_means(raw[key].reshape(-1), boundary_bins, self.nbins)[0]
                                 for key in ('bc_left', 'bc_right'))
            causal_loss = sums / self.base_counts.to(sums) + boundary
        else:
            causal_loss = means
        weights = self._weights(causal_loss)
        self.weights, self.bin_loss = weights.detach().cpu(), causal_loss.detach().cpu()
        objective = dict(engine.objective_raw(raw, points))
        objective['res'] = weights[bins] * objective['res'].reshape(-1)
        if self.method == 'causal_as':
            for key in ('bc_left', 'bc_right'):
                objective[key] = weights[boundary_bins] * objective[key].reshape(-1)
        self.stats['empty_sampled_bins'] = int((counts == 0).sum())
        return sum(engine.loss_coefficient(k) * value.mean() for k, value in objective.items())

    def loss_for_lbfgs(self, engine, raw, points, ids):
        # Reuse the phase-boundary causal mask; never recompute it inside a line search.
        weights = self.weights.to(device=points.device, dtype=points.dtype).detach()
        objective = dict(engine.objective_raw(raw, points))
        objective['res'] = weights[_bins(points, engine, self.nbins)] * objective['res'].reshape(-1)
        if self.method == 'causal_as':
            boundary_bins = _bins(engine.bc_left_points, engine, self.nbins)
            for key in ('bc_left', 'bc_right'):
                objective[key] = weights[boundary_bins] * objective[key].reshape(-1)
        return sum(engine.loss_coefficient(k) * value.mean() for k, value in objective.items()
                   if value.numel() and engine.loss_coefficient(k) != 0)

    def after_step(self, engine):
        completed = int(engine.model_step) + 1  # engine calls hook before increment
        if (float(self.weights.min()) > self.threshold or completed - self.stage_start >= self.stage_steps):
            if self.epsilon_index + 1 < len(self.epsilons):
                self.epsilon_index += 1
                self.stage_start = completed
        self.stats.update(epsilon=self.epsilon, p=self.p, last_refresh_step=self.last_refresh)

    def state_dict(self):
        names = ('epsilon_index', 'stage_start', 'last_refresh', 'selected_ids', 'base_ids',
                 'base_counts', 'bin_loss', 'weights', 'original_ids', 'bank_bins', 'p')
        return {**super().state_dict(), 'state': {name: _clone(getattr(self, name)) for name in names}}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for name, value in state['state'].items():
            setattr(self, name, _clone(value))


def make_policy(method, engine):
    """Method IDs are explicit; enhanced controls receive BRDR exactly once."""
    aliases = {'d': 'd_local', 'enhanced_d_local': 'd_local', 'rard': 'rar_d', 'sapinn': 'sa_pinn', 'gpinn': 'g_pinn',
               'plain_joint': 'joint', 'plain_round_robin': 'round_robin',
               'enhanced_d_reference': 'd_reference', 'paper_sa': 'sa_pinn',
               'paper_gpinn': 'g_pinn', 'paper_brdr': 'brdr', 'paper_rba': 'rba',
               'paper_rad': 'rad', 'paper_rar_d': 'rar_d'}
    method = aliases.get(method, method)
    if method in ('enhanced_joint', 'enhanced_round_robin', 'enhanced_ab'):
        method = 'brdr'
    if method in ('joint', 'round_robin', 'ab', 'a_only', 'b_only'):
        return BRDRPolicy('brdr', engine) if engine.cfg.get('profile', 'plain') == 'enhanced' else None
    if method == 'brdr':
        return BRDRPolicy(method, engine)
    if method in ('d_local', 'd_reference', 'd_sampling_only', 'd_uniform', 'd_reset_history', 'd_global_knn', 'd_window_allpoint'):
        return DPolicy(method, engine)
    if method in ('rad', 'rar_d'):
        return DistributionPolicy(method, engine)
    if method == 'rba':
        return RBAPolicy(method, engine)
    if method == 'sa_pinn':
        return SAPolicy(method, engine)
    if method == 'g_pinn':
        return GPINNPolicy(method, engine)
    if method in ('tcas', 'causal_as'):
        return CausalPolicy(method, engine)
    raise ValueError(f'Unknown policy method: {method}')
