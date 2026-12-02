"""Predeclared E7 comparisons. Network budgets count ALL attempted theta updates."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

PDES = ('burgers', 'allen_cahn', 'advection_diffusion')
PRIMARY = ('joint','round_robin','ab','d_local','d_reference','tcas','causal_as',
           'sa_pinn','gpinn','brdr','rba','rad','rar_d')
ENHANCED = ('enhanced_joint','enhanced_round_robin','enhanced_ab','enhanced_d_local')
ABLATIONS = ('a_only','b_only','d_sampling_only','d_uniform','d_reset_history',
             'd_global_knn','d_window_allpoint')
SUITES = {'primary': PRIMARY, 'enhanced': ENHANCED,
          'ablations': ('joint','ab','d_local','d_reference','brdr') + ABLATIONS,
          'all': PRIMARY + ENHANCED + ABLATIONS}
COMPLETE_INTERNAL = ENHANCED + ('enhanced_d_reference',)
PAPER_METHODS = ('paper_sa', 'paper_gpinn', 'paper_brdr', 'paper_rba', 'paper_rad', 'paper_rar_d')
COMPLETE = COMPLETE_INTERNAL + PAPER_METHODS
SUITES['complete'] = COMPLETE
SUPPORTED_PDES = {m: PDES for m in ENHANCED}
SUPPORTED_PDES.update({
    'enhanced_d_reference': ('burgers', 'allen_cahn'),
    'paper_sa': ('burgers', 'allen_cahn'),
    'paper_gpinn': ('burgers',),
    'paper_brdr': ('burgers', 'allen_cahn'),
    'paper_rba': ('allen_cahn',),
    'paper_rad': ('burgers',),
    'paper_rar_d': ('burgers',),
})
SUPPORT = SUPPORTED_PDES
LABELS = dict(joint='Fixed-PN (base)', round_robin='Round-Robin (base)', ab='A+B',
              d_local='D-PINN (base)', d_reference='D-PINN reference (base)',
              tcas='TCAS', causal_as='Causal AS', sa_pinn='SA-PINN',
              gpinn='gPINN', brdr='BRDR', rba='RBA', rad='RAD', rar_d='RAR-D',
              enhanced_joint='Fixed-PN', enhanced_round_robin='Round-Robin',
              enhanced_ab='A+B (shared backend)', enhanced_d_local='D-PINN',
              a_only='A-only', b_only='Fixed-rotation + B',
              d_sampling_only='D-PINN sampling only', d_uniform='BRDR + uniform refresh',
              d_reset_history='D-PINN history reset', d_global_knn='D-PINN global k-NN',
              d_window_allpoint='D-PINN stratified all-point')
LABELS.update(enhanced_d_reference='D-PINN reference (shared backend)',
              paper_sa='SA-PINN (literature)', paper_gpinn='gPINN (literature)',
              paper_brdr='BRDR (literature)', paper_rba='RBA (literature)',
              paper_rad='RAD (literature)', paper_rar_d='RAR-D (literature)')

def config_hash(config):
    data={k:v for k,v in config.items() if k not in ('config_id',)}
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def make_config(method, pde='burgers', seed=101, max_updates=30000, smoke=False):
    if method not in SUITES['all'] or pde not in PDES:
        raise ValueError('Unknown method or PDE')
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32:
        raise ValueError('seed must be uint32')
    if isinstance(max_updates,bool) or not isinstance(max_updates,int) or max_updates<1:
        raise ValueError('max_updates must be a positive integer')
    enhanced=method in ENHANCED
    cfg=dict(version='E7.2', method=method,pde=pde,profile='enhanced' if enhanced else 'plain',
        autograd_multithreading=False,
        seed=seed,max_updates=max_updates,smoke=bool(smoke),batch_size=2048,pool_size=12288,
        window_count=3,block_steps=100,condition_points=256,control_points=256,audit_points=512,
        control_condition_points=64,audit_condition_points=128,
        model=dict(width=256 if enhanced else 64,depth=4,embed_dim=256,num_blocks=3,pi_init=enhanced),
        optimizer=dict(kind='soap' if enhanced else 'adam',learning_rate=.001,
            schedule_free=enhanced,warmup_steps=500 if enhanced else 0,decay_rate=.9,decay_steps=1000,
            precondition_frequency=2,gradient_clip=False),
        loss_coefficients=dict(res=1.,ics=1.,bc_left=1.,bc_right=1.),
        normalization='sample_mean_common_protocol',
        causal=enhanced,causal_bins=16,causal_tolerance=1.,gradnorm=enhanced,gradnorm_every=1000,
        ab=dict(warmup_steps=500,calibration_every=5,calibration_steps=20,calibration_fraction=.1,
                calibration_min_relative_gain=.001,prediction_relative_tolerance=1e-6),
        policy=dict(refresh_interval=100,temporal_bins=16,epsilon_schedule=[.01,.1,1.,10.,100.],
                    stage_steps=10000,convergence_threshold=.99,scan_chunk=512,
                    beta_c=.999,beta_w=.999,clip_ratio=100.,replace_fraction=.2,idw_power=1.,
                    neighbors=8,k=1.,c=1.,initial_points=12288,n_max=24576,add_points=512,
                    gradient_weight=.01),
        evaluation_checkpoints=[3000,9000,30000],
        comparison_scope='Common MLP/Adam mechanism adaptation; enhanced comparisons are a separate stratum.',
        selection_rule='No reference solution, test error or best-seed selection in training.',
        budget_definition='All attempted network-theta optimizer steps including discarded proposals; auxiliary updates separately charged.',
        b_only_definition='Every calibration interval use the next fixed window-heavy quota; paired check against joint; no A ranking.',
        reference_is_evaluation_only=True)
    if method in ('tcas','causal_as','rad','rar_d'):
        cfg['policy']['refresh_interval']=500 if method=='causal_as' else 1000
    if smoke:
        cfg.update(batch_size=24,pool_size=96,block_steps=3,condition_points=12,
                   control_points=24,audit_points=36,control_condition_points=8,audit_condition_points=12,
                   causal_bins=4,gradnorm_every=12)
        cfg['model'].update(width=8,depth=2,embed_dim=8,num_blocks=1,pi_init=False)
        cfg['optimizer']['warmup_steps']=2 if enhanced else 0
        cfg['ab'].update(warmup_steps=3,calibration_every=1,calibration_steps=1,calibration_fraction=.1)
        cfg['policy'].update(refresh_interval=3,temporal_bins=4,stage_steps=6,scan_chunk=32,
                             initial_points=96,n_max=144,add_points=12)
        cfg['evaluation_checkpoints']=[]
    if max_updates % (cfg['window_count']*cfg['block_steps']):
        raise ValueError('Update budget must finish a full round-robin cycle')
    cfg['config_id']=config_hash(cfg)
    return cfg

def build_plan(suite='all', pdes=PDES, seeds=(101,102,103,104,105), budget=30000, smoke=False):
    if suite not in SUITES: raise ValueError('Unknown suite')
    if len(set(seeds))!=len(seeds) or len(set(pdes))!=len(pdes): raise ValueError('Duplicate seeds/PDEs')
    if any(p not in PDES for p in pdes): raise ValueError('Unknown PDE')
    if suite == 'complete':
        return [make_complete_config(m,p,s,budget,smoke)
                for p in pdes for s in seeds for m in COMPLETE if p in SUPPORTED_PDES[m]]
    return [make_config(m,p,s,budget,smoke) for p in pdes for s in seeds for m in dict.fromkeys(SUITES[suite])]


def coverage_rows(suite='complete', pdes=PDES):
    """Freeze unsupported combinations explicitly; absence is not failed training."""
    if suite not in SUITES or any(p not in PDES for p in pdes):
        raise ValueError('Unknown suite/PDE')
    rows = []
    for pde in pdes:
        for method in dict.fromkeys(SUITES[suite]):
            supported = suite != 'complete' or pde in SUPPORTED_PDES[method]
            reason = ''
            if not supported:
                reason = ('No verified complete author recipe for this exact PDE, coefficients, '
                          'initial condition and boundary conditions; deliberately not adapted.')
                if method == 'enhanced_d_reference':
                    reason = 'The original-D mechanism control is predeclared for Burgers and Allen-Cahn only.'
            rows.append(dict(method=method, label=LABELS[method], pde=pde,
                             supported=supported, status='planned' if supported else 'not_applicable',
                             reason=reason))
    return rows


def _phase(optimizer, updates, learning_rate=.001, **kwargs):
    phase = dict(optimizer=optimizer, updates=int(updates), learning_rate=float(learning_rate),
                 betas=[.9,.999], eps=1e-8, reset_optimizer=True, refresh_before=False)
    phase.update(kwargs)
    return phase


def _complete_recipe_metadata(method, pde):
    path = Path(__file__).resolve().parent / 'research' / 'complete_recipes.json'
    catalog = json.loads(path.read_text(encoding='utf-8'))
    key = f'{method}:{pde}'
    if key not in catalog['recipes']:
        raise ValueError(f'Missing reviewed recipe metadata: {key}')
    result = copy.deepcopy(catalog['recipes'][key])
    result['limitations'] = copy.deepcopy(catalog['common_limitations']) + result['limitations']
    result['source_status'] = catalog['source_status']
    return result


def make_complete_config(method, pde='burgers', seed=201, max_updates=30000, smoke=False):
    """Original mechanisms/schedules under a ceiling, not a 30k author reproduction.

    The legacy make_config remains unchanged so archived E7.2 config hashes retain
    their meaning. Complete recipes deliberately have a new version and identity.
    """
    if method not in COMPLETE or pde not in PDES:
        raise ValueError('Unknown complete method or PDE')
    if pde not in SUPPORTED_PDES[method]:
        raise ValueError(f'No reviewed complete recipe for {method}/{pde}; record N/A')
    if isinstance(max_updates,bool) or not isinstance(max_updates,int) or max_updates < 1:
        raise ValueError('max_updates must be a positive integer')
    internal = method in COMPLETE_INTERNAL
    base_method = 'enhanced_d_local' if method == 'enhanced_d_reference' else method
    if not internal:
        base_method = 'joint'
    # Old smoke profiles require a multiple of nine. This scaffold does not set
    # the new run's ceiling; original phase lengths are declared separately.
    cfg = make_config(base_method,pde,seed,36 if smoke else 30000,smoke)
    cfg.update(version='E7.3', method=method, max_updates=max_updates,
               recipe_protocol='complete-recipes-v1',
               comparison_family='internal' if internal else 'literature',
               pairing_group='enhanced_shared' if internal else f'{method}:{pde}',
               dtype='float32', full_batch=False,
               boundary_points=cfg['condition_points'], condition_grid=False,
               sampling_design='uniform', bc_sampling='midpoints' if internal else 'random',
               phases=[], recipe=_complete_recipe_metadata(method,pde),
               comparison_scope='Complete recipe comparison; architectures, data counts and optimizer work differ.',
               budget_definition='Ceiling on attempted network updates including discarded AB proposals; '
                                 'keep original phase lengths and learning-rate clocks, with no padding. '
                                 'Record closures, derivative work, attention updates, sampling scans and elapsed time separately.')
    if internal:
        cfg['model']['kind'] = 'piratenet'
        cfg['recipe']['original_budget'] = {'network_update_cap': max_updates,
                                             'kind': 'project protocol, not an author reproduction'}
        cfg['policy']['loss_normalization'] = 'sample_mean_common_protocol'
    else:
        cfg.update(profile='plain', causal=False, gradnorm=False, full_batch=True,
                   normalization='sample_mean_common_protocol',
                   block_steps=100, condition_points=0, boundary_points=0,
                   evaluation_checkpoints=[3000,9000,20000,30000])
        cfg['model'] = dict(kind='paper_mlp', width=64, depth=3, pi_init=False,
                            input_transform='raw_xt', output_transform='identity',
                            initializer='glorot_truncated_normal')
        cfg['optimizer'] = dict(kind='adam', learning_rate=.001, betas=[.9,.999], eps=1e-8,
                                schedule_free=False, warmup_steps=0, gradient_clip=False)
        cfg['policy']['loss_normalization'] = 'sample_mean'
        if method == 'paper_sa':
            ac = pde == 'allen_cahn'
            cfg.update(pool_size=20000 if ac else 10000,
                       condition_points=512 if ac else 100, boundary_points=100,
                       sampling_design='latin_hypercube', condition_grid=True,
                       condition_grid_size=512, condition_grid_endpoint=not ac,
                       sampling_fold_time=True)
            cfg['model'].update(width=128 if ac else 20, depth=4 if ac else 8)
            beta1 = .99 if ac else .9
            cfg['policy'].update(alpha_res_init=[0.,1.], alpha_ic_init=[0.,100. if ac else 1.],
                                 alpha_lr=.005, alpha_betas=[beta1,.999], alpha_eps=1e-7,
                                 alpha_max=None)
            cfg['phases'] = [_phase('adam',10000,.005,betas=[beta1,.999],eps=1e-7),
                             _phase('lbfgs',10000,.8)]
        elif method == 'paper_gpinn':
            cfg.update(pool_size=1500, sampling_design='hammersley')
            cfg['model'].update(width=32, depth=3, output_transform='hard_burgers_exp')
            cfg['policy']['gradient_weight'] = .0001
            cfg['loss_coefficients'].update(ics=0.,bc_left=0.,bc_right=0.)
            cfg['phases'] = [_phase('adam',20000), _phase('lbfgs',15000,1.)]
        elif method == 'paper_brdr':
            ac = pde == 'allen_cahn'
            cfg.update(pool_size=25600 if ac else 10000, condition_points=512 if ac else 100,
                       boundary_points=0 if ac else 100, condition_grid=True,
                       condition_grid_size=512 if ac else 100, condition_grid_endpoint=True,
                       sampling_design='latin_hypercube', normalization='author_full_pool')
            cfg['model'].update(kind='paper_modified_mlp', width=128, depth=6,
                                initializer='torch_default', gate_blend='z_u',
                                input_transform='fourier_periodic' if ac else 'normalized_xt',
                                fourier_modes=10, fourier_order='sin_cos',
                                constant_feature=False, normalized_time=True)
            cfg['policy'].update(beta_c=.999, beta_w=.999,
                                 loss_normalization='author_full_pool')
            if ac:
                cfg['loss_coefficients'].update(bc_left=0.,bc_right=0.)
            else:
                cfg['loss_coefficients'].update(bc_left=.5,bc_right=.5)
            cfg['phases'] = [_phase('adam',300000 if ac else 40000,
                                    lr_schedule='exponential', decay_rate=.99,
                                    decay_steps=750 if ac else 100, decay_staircase=False)]
        elif method == 'paper_rba':
            cfg.update(pool_size=25600, condition_points=512, boundary_points=0,
                       condition_grid=True, condition_grid_size=512, condition_grid_endpoint=False,
                       sampling_design='latin_hypercube')
            cfg['model'].update(kind='paper_modified_mlp', width=128, depth=6,
                                initializer='glorot_normal_keep_bias', gate_blend='z_v',
                                input_transform='fourier_periodic', fourier_modes=10,
                                fourier_order='cos_sin', constant_feature=True, normalized_time=False)
            cfg['policy'].update(gamma=.999, eta=.001, initial_weight=0., init_mode=1)
            cfg['loss_coefficients'].update(ics=100.,bc_left=0.,bc_right=0.)
            cfg['phases'] = [_phase('adam',300000, lr_schedule='exponential',
                                    decay_rate=.9, decay_steps=5000, decay_staircase=True)]
        elif method in ('paper_rad','paper_rar_d'):
            rad = method == 'paper_rad'
            cfg.update(dtype='float64', pool_size=2000 if rad else 1000, sampling_design='uniform')
            cfg['model'].update(width=64, depth=3, output_transform='hard_burgers_time')
            cfg['loss_coefficients'].update(ics=0.,bc_left=0.,bc_right=0.)
            cfg['policy'].update(k=1. if rad else 2., c=1. if rad else 0.,
                                 initial_points=2000 if rad else 1000, n_max=2000, add_points=10,
                                 candidate_points=100000, refresh_via_phases=True)
            cfg['phases'] = [_phase('adam',15000), _phase('lbfgs',1000,1.)]
            for cycle in range(100):
                cfg['phases'].extend([
                    _phase('adam',1000,refresh_before=True,cycle=cycle+1),
                    _phase('lbfgs',1000,1.,cycle=cycle+1)])
        cfg['batch_size'] = cfg['pool_size']
        # This mirrors the first phase for components inspecting optimizer settings
        # before the phase-aware engine constructs its first optimizer.
        cfg['optimizer'].update({k:v for k,v in cfg['phases'][0].items()
                                 if k not in ('optimizer','updates','reset_optimizer','refresh_before','cycle')})
        for phase in cfg['phases']:
            if phase['optimizer'] == 'lbfgs':
                phase.update(freeze_policy=True, freeze_points=True, history_size=100,
                             line_search='strong_wolfe', tolerance_grad=1e-7,
                             tolerance_change=1e-9)
    if smoke:
        # Explicitly a diagnostic identity, never pooled with complete-run results.
        cfg['recipe']['limitations'].append('Smoke mode reduces model, data and phases; it is not a scientific result.')
        if not internal:
            cfg.update(pool_size=48, batch_size=48,
                       condition_points=12 if cfg['condition_points'] else 0,
                       boundary_points=6 if cfg['boundary_points'] else 0)
            cfg['model'].update(width=8, depth=2)
            cfg['policy'].update(initial_points=48,n_max=60,add_points=2,candidate_points=96)
            # Preserve phase transitions while keeping even adaptive-sampler
            # diagnostic plans short enough to inspect without a full experiment.
            cfg['phases'] = [dict(p, updates=3 if p['optimizer']=='adam' else 2)
                             for p in cfg['phases'][:4]]
        cfg['evaluation_checkpoints'] = []
    cfg['config_id'] = config_hash(cfg)
    return cfg
