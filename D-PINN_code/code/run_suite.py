"""Frozen, resumable multi-PDE experiment queue. Importing never starts training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parent
DEFAULT_PDES = ('burgers', 'allen_cahn', 'advection_diffusion')
DEFAULT_SEEDS = (201, 202, 203, 204, 205)
SCHEMA_VERSION = 2
RECIPE_PROTOCOL = 'complete-recipes-v1'
EARLY_TERMINAL_REASONS = frozenset(('recipe_finished', 'optimizer_tolerance'))


def json_safe(value):
    """Preserve invalid numeric measurements as null, never as fake zeros."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'item'):
        return json_safe(value.item())
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(json_safe(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def frozen_sources():
    paths = list(ROOT.glob('*.py')) + list(ROOT.glob('*.json'))
    for directory in ('data', 'vendor', 'research'):
        paths.extend(p for p in (ROOT / directory).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts
                     and p.suffix.lower() in ('.py', '.json', '.mat', '.npz', '.npy', '.txt'))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths))}


def check_frozen(expected):
    changed = [name for name, digest in expected.items()
               if not (ROOT / name).is_file()
               or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if changed:
        raise RuntimeError('Code/reference changed; resume refused: ' + ', '.join(changed[:8]))


def case_key(cfg):
    return f"{cfg['pde']}/{cfg['profile']}/{cfg['method']}/seed_{cfg['seed']}"


def validate_plan(plan):
    seen = set()
    for cfg in plan:
        required = ('pde', 'profile', 'method', 'seed', 'max_updates', 'config_id', 'block_steps')
        if any(key not in cfg for key in required):
            raise ValueError('Incomplete experiment configuration')
        key = case_key(cfg)
        if key in seen:
            raise ValueError('Duplicated experiment: ' + key)
        seen.add(key)
        block = int(cfg['block_steps'])
        needs_cycle = cfg.get('recipe_protocol') != RECIPE_PROTOCOL or cfg['method'] == 'enhanced_round_robin'
        if block < 1 or int(cfg['max_updates']) < 1 or (needs_cycle and int(cfg['max_updates']) % (3 * block)):
            raise ValueError('Every budget must contain complete three-window cycles')
        if cfg.get('recipe_protocol') == RECIPE_PROTOCOL:
            if cfg.get('comparison_family') not in ('internal', 'literature') or not cfg.get('pairing_group'):
                raise ValueError('Complete recipes require an explicit comparison family and pairing group')
            if not isinstance(cfg.get('recipe'), dict) or not cfg['recipe'].get('id'):
                raise ValueError('Complete recipes require frozen recipe provenance')
    if not plan:
        raise ValueError('No experiments selected')


def randomized_plan(plan, order_seed=20261024):
    """Freeze random order before observing outcomes; pair within PDE and seed."""
    groups = {}
    for cfg in plan:
        groups.setdefault((cfg['pde'], cfg['seed']), []).append(cfg)
    rng = random.Random(order_seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    result = []
    for key in keys:
        rows = sorted(groups[key], key=lambda x: (x['profile'], x['method']))
        rng.shuffle(rows)
        result.extend(rows)
    return result


def protocol_terminal(row, cfg):
    paid = row.get('cost', {}).get('paid_updates')
    cap = cfg['max_updates']
    if isinstance(paid, bool) or not isinstance(paid, int) or not 0 < paid <= cap:
        return False
    if paid == cap:
        return True
    return bool(cfg.get('recipe_protocol') == RECIPE_PROTOCOL
                and row.get('terminal_valid') is True
                and row.get('stop_reason') in EARLY_TERMINAL_REASONS)


def is_complete(row, cfg):
    test = row.get('test') or {}
    value = test.get('relative_l2')
    finite = isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
    return bool(row.get('execution_status') == 'completed'
                and protocol_terminal(row, cfg) and row.get('evaluation_valid')
                and row.get('config_id') == cfg['config_id']
                and finite)


def normalize_result(row, cfg, engine=None):
    result = dict(row or {})
    for key in ('pde', 'method', 'profile', 'seed', 'config_id'):
        result[key] = cfg[key]
    result['requested_paid_updates'] = cfg['max_updates']
    for key in ('recipe_protocol', 'recipe', 'pairing_group', 'comparison_family'):
        if key in cfg:
            result[key] = cfg[key]
    result.setdefault('cost', dict(getattr(engine, 'cost', {})))
    result.setdefault('retained_updates', getattr(engine, 'model_step', 0))
    result['budget_satisfied'] = result['cost'].get('paid_updates') == cfg['max_updates']
    test = result.get('test') or {}
    if 'terminal_relative_l2' in test and 'final_time_l2' not in test:
        test = dict(test, final_time_l2=test['terminal_relative_l2'])
        result['test'] = test
    core = ('relative_l2', 'rmse', 'max_absolute_error')
    valid = all(isinstance(test.get(k), (int, float)) and math.isfinite(test[k])
                and test[k] >= 0 for k in core)
    result['evaluation_valid'] = bool(result.get('evaluation_valid', valid) and valid)
    terminal = protocol_terminal(result, cfg)
    result.setdefault('execution_status', 'completed' if terminal else 'paused')
    if result['execution_status'] == 'completed' and not terminal:
        result['execution_status'] = 'incomplete'
    if result['execution_status'] == 'completed' and not result['evaluation_valid']:
        result['execution_status'] = 'failed'
        result.setdefault('stop_reason', 'nonfinite_or_missing_evaluation')
    result['protocol_completed'] = bool(result['execution_status'] == 'completed' and terminal and result['evaluation_valid'])
    result['test_used_for_selection'] = False
    return json_safe(result)


def gather_records(folder, manifest):
    records = []
    for cfg in manifest['plan']:
        path = folder / 'cases' / case_key(cfg) / 'summary.json'
        if path.exists():
            row = read_json(path)
            for key in ('recipe_protocol', 'recipe', 'pairing_group', 'comparison_family'):
                if key in cfg:
                    row.setdefault(key, cfg[key])
            records.append(row)
        else:
            records.append(dict(**{k: cfg[k] for k in ('pde', 'profile', 'method', 'seed', 'config_id',
                                                      'recipe_protocol', 'recipe', 'pairing_group', 'comparison_family') if k in cfg},
                                requested_paid_updates=cfg['max_updates'], execution_status='pending',
                                budget_satisfied=False, protocol_completed=False, evaluation_valid=False, cost={}, test=None))
    return records


def refresh_summary(folder, manifest):
    rows = gather_records(folder, manifest)
    complete = all(is_complete(row, cfg) for row, cfg in zip(rows, manifest['plan']))
    summary = dict(schema_version=manifest.get('schema_version', 1), created_at=manifest['created_at'],
                   updated_at=utc_now(), mode=manifest['mode'], planned=manifest['plan'],
                   recipe_protocol=manifest.get('recipe_protocol'), coverage=manifest.get('coverage', []),
                   records=rows, completed=complete, campaign_dir=str(folder),
                   smoke=manifest['mode'] == 'smoke', benchmark=manifest['mode'] == 'benchmark')
    write_json(folder / 'campaign_summary.json', summary)
    return summary


def make_plan(args):
    from suite_config import build_plan
    mode = getattr(args, 'requested_command', args.command)
    smoke = mode == 'smoke'
    seeds = args.seeds if args.seeds is not None else ([99001] if mode in ('smoke', 'benchmark') else DEFAULT_SEEDS)
    budget = args.steps if args.steps is not None else (36 if smoke else 1200 if mode == 'benchmark' else 30000)
    plan = build_plan(suite=args.suite, pdes=tuple(args.pdes), seeds=tuple(seeds),
                      budget=budget, smoke=smoke)
    if args.methods:
        chosen = set(args.methods)
        available = {cfg['method'] for cfg in plan}
        if chosen - available:
            raise ValueError('Methods not in selected suite: ' + ', '.join(sorted(chosen - available)))
        plan = [cfg for cfg in plan if cfg['method'] in chosen]
    validate_plan(plan)
    return randomized_plan(plan, args.order_seed)


def environment(device):
    import torch
    return dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                cuda_runtime=torch.version.cuda, device=device,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                deterministic_algorithms='enabled_warn_only', tf32=False,autograd_multithreading=False)


def show_plan(plan, mode):
    print(f'Mode: {mode}; planned cases: {len(plan)}', flush=True)
    print('Methods: ' + ', '.join(sorted({cfg['method'] for cfg in plan})), flush=True)
    print('PDEs: ' + ', '.join(sorted({cfg['pde'] for cfg in plan})), flush=True)
    print('Seeds: ' + ', '.join(map(str, sorted({cfg['seed'] for cfg in plan}))), flush=True)
    print('Paid update cap per case: ' + ', '.join(map(str, sorted({cfg['max_updates'] for cfg in plan}))), flush=True)
    if all(cfg.get('recipe_protocol') == RECIPE_PROTOCOL for cfg in plan):
        print('Complete protocol: literature baselines retain their original networks and optimizers; early termination on tolerance is recorded with actual cost.', flush=True)
    print('Results are descriptive at the declared budget; convergence is not guaranteed.', flush=True)


def latest_campaign(output, prefer_formal=False):
    formal = output / 'latest_formal_campaign.txt'
    if prefer_formal and not formal.exists():
        raise FileNotFoundError('No active formal campaign found. Start a new run first, or pass --campaign explicitly to resume.')
    pointer = formal if prefer_formal else output / 'latest_campaign.txt'
    if not pointer.exists():
        raise FileNotFoundError('No campaign yet; run check and a short test first')
    folder = Path(pointer.read_text(encoding='utf-8').strip()).resolve()
    if not (folder / 'manifest.json').is_file():
        raise FileNotFoundError('Latest campaign manifest is missing')
    if prefer_formal and read_json(folder / 'manifest.json').get('mode') != 'run':
        raise ValueError('Active campaign pointer refers to a non-formal run; pass --campaign explicitly to resume.')
    return folder


def validate_stage_overlap(plan, stage_methods, stage):
    if not any(cfg['method'] in stage_methods for cfg in plan):
        raise ValueError(f'Stage {stage} has no methods in common with the frozen campaign plan.')


def stage_methods_for(plan, stage):
    if stage == 'all':
        return {cfg['method'] for cfg in plan}
    if stage in ('internal', 'enhanced'):
        return {cfg['method'] for cfg in plan if cfg.get('comparison_family') == 'internal'}
    if stage == 'literature':
        return {cfg['method'] for cfg in plan if cfg.get('comparison_family') == 'literature'}
    raise ValueError('Complete-suite campaigns only support stages: all, internal, literature.')


def pairing_key(cfg):
    group = cfg.get('pairing_group')
    return (cfg['pde'], group, cfg['seed']) if group else None


def load_resume_manifest(args):
    folder = Path(args.campaign).resolve() if args.campaign else latest_campaign(args.output, prefer_formal=True)
    manifest = read_json(folder / 'manifest.json')
    if manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('recipe_protocol') != RECIPE_PROTOCOL:
        raise ValueError('Legacy paused campaign is preserved read-only and cannot be resumed under the updated protocol; start a new campaign instead.')
    if manifest['environment']['device'] != args.device:
        raise ValueError('Resume device differs from the frozen manifest')
    check_frozen(manifest['source_hashes'])
    validate_plan(manifest['plan'])
    return folder, manifest


def run_campaign(args):
    # Reject old protocols before importing the engine, creating directories,
    # clearing STOP, changing a pointer, or touching any saved run.
    resumed = load_resume_manifest(args) if args.command == 'resume' else None
    import torch
    from training_engine import Engine, run_one_budget
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    torch.set_num_threads(4)
    torch.autograd.set_multithreading_enabled(False)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.command == 'resume':
        folder, manifest = resumed
    else:
        plan = make_plan(args)
        if not all(cfg.get('recipe_protocol') == RECIPE_PROTOCOL for cfg in plan):
            raise ValueError('New runs require --suite complete; legacy suites are kept for read-only inspection.')
        selected_stage = args.stage or 'all'
        validate_stage_overlap(plan, stage_methods_for(plan, selected_stage), selected_stage)
        from suite_config import coverage_rows
        coverage = coverage_rows(suite=args.suite, pdes=tuple(args.pdes))
        if args.methods:
            coverage = [r for r in coverage if r['method'] in args.methods]
        args.output.mkdir(parents=True, exist_ok=True)
        folder = args.output / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + args.command + '_' + uuid.uuid4().hex[:8])
        folder.mkdir(exist_ok=False)
        manifest = dict(schema_version=SCHEMA_VERSION, recipe_protocol=RECIPE_PROTOCOL,
                        created_at=utc_now(), mode=args.command, coverage=coverage,
                        plan=plan, order_seed=args.order_seed, environment=environment(args.device),
                        source_hashes=frozen_sources(), checkpoints=[3000, 9000, 30000],
                        budget_rule='paid_update_cap_includes_discarded_trials; validated_recipe_or_optimizer_termination_may_finish_early',
                        evaluation_rule='final_and_predeclared_checkpoints_only_no_test_selection')
        write_json(folder / 'manifest.json', manifest)
        (args.output / 'latest_campaign.txt').write_text(str(folder), encoding='utf-8')
        if args.command == 'run':
            (args.output / 'latest_formal_campaign.txt').write_text(str(folder), encoding='utf-8')
        write_json(folder / 'request.json', vars(args))
    stage_file = folder / 'active_stage.json'
    stage = args.stage or (read_json(stage_file)['stage'] if args.command == 'resume' and stage_file.exists() else 'all')
    stage_methods = stage_methods_for(manifest['plan'], stage)
    validate_stage_overlap(manifest['plan'], stage_methods, stage)
    show_plan(manifest['plan'], manifest['mode'])
    print('Current stage: ' + stage + '; existing complete cases will be reused.', flush=True)
    print('Results: ' + str(folder), flush=True)
    interrupted = [False]
    old_handler = signal.getsignal(signal.SIGINT)
    def request_stop(signum=None, frame=None):
        interrupted[0] = True
        print('Pause requested; finishing the current safe decision and saving state.', flush=True)
    signal.signal(signal.SIGINT, request_stop)
    break_signal = getattr(signal, 'SIGBREAK', None)
    old_break = signal.getsignal(break_signal) if break_signal else None
    if break_signal:
        signal.signal(break_signal, request_stop)
    started = time.perf_counter()
    short_mode = manifest['mode'] in ('smoke', 'benchmark')
    wall_limit = min(args.hard_seconds, 1200.) if short_mode else None
    def stop_requested():
        return interrupted[0] or (folder / 'STOP').exists() or (
            wall_limit is not None and time.perf_counter() - started >= wall_limit - 15.)
    initial_hashes = {}
    configs_by_key = {case_key(cfg): cfg for cfg in manifest['plan']}
    for row in gather_records(folder, manifest):
        if row.get('initial_parameter_hash') and row.get('initial_data_hash'):
            key = pairing_key(configs_by_key[case_key(row)])
            if key is None:
                continue
            values = (row['initial_parameter_hash'], row['initial_data_hash'])
            if key in initial_hashes and initial_hashes[key] != values:
                raise RuntimeError('Saved paired initial hashes conflict')
            initial_hashes[key] = values
    lock_path = folder / '.runner.lock'
    try:
        with lock_path.open('x', encoding='utf-8') as handle:
            json.dump(dict(pid=os.getpid(), started_at=utc_now()), handle)
    except FileExistsError:
        raise RuntimeError('This campaign is already locked by a runner. Do not start a second continuation; inspect any stale lock after a hard crash.')
    if args.command == 'resume' and (folder / 'STOP').exists():
        (folder / 'STOP').unlink()
    write_json(stage_file, dict(stage=stage, updated_at=utc_now()))
    try:
        refresh_summary(folder, manifest)
        for number, cfg in enumerate(manifest['plan'], 1):
            if cfg['method'] not in stage_methods:
                continue
            if stop_requested():
                break
            case_folder = folder / 'cases' / case_key(cfg)
            prior_path = case_folder / 'summary.json'
            prior = read_json(prior_path) if prior_path.exists() else None
            if prior and is_complete(prior, cfg):
                continue
            if prior and prior.get('execution_status') == 'failed' and not args.retry_failed:
                continue
            check_frozen(manifest['source_hashes'])
            case_folder.mkdir(parents=True, exist_ok=True)
            config_path = case_folder / 'config.json'
            if config_path.exists() and read_json(config_path) != json_safe(cfg):
                raise ValueError('Saved case configuration changed; refusing overwrite')
            write_json(config_path, cfg)
            attempts_folder = case_folder / 'attempts'
            attempts_folder.mkdir(exist_ok=True)
            unfinished_attempts = [path for path in attempts_folder.glob('*.json')
                                   if read_json(path).get('execution_status') == 'running']
            if unfinished_attempts:
                # A hard crash can spend work after the last durable checkpoint.
                # Never silently replay that suffix with a refunded budget.
                old_cost = (prior or {}).get('cost', {})
                row = normalize_result(dict(execution_status='failed', evaluation_valid=False,
                        stop_reason='unclosed_attempt_exact_resume_refused', cost=old_cost,
                        error='A prior attempt was not closed cleanly. Its uncheckpointed cost is unknown; start a separate explicit campaign after inspection.'), cfg)
                row['case_dir'] = str(case_folder)
                write_json(prior_path, row)
                refresh_summary(folder, manifest)
                print('Unclosed prior attempt; exact resume refused and failure preserved.', flush=True)
                continue
            attempt_number = len(list(attempts_folder.glob('*.json'))) + 1
            attempt_path = attempts_folder / f'{attempt_number:04d}.json'
            attempt = dict(attempt=attempt_number, started_at=utc_now(), execution_status='running',
                           config_id=cfg['config_id'], paid_before=None, paid_after=None,
                           interrupted_suffix_cost_unknown=False)
            write_json(attempt_path, attempt)
            print(f"[{number}/{len(manifest['plan'])}] {case_key(cfg)}", flush=True)
            engine = None
            init = None
            arm_started = time.perf_counter()
            try:
                engine = Engine(cfg, device=args.device)
                init = (engine.parameter_hash(), engine.initial_data_hash())
                key = pairing_key(cfg)
                if key is not None:
                    if key in initial_hashes and initial_hashes[key] != init:
                        raise RuntimeError('Same-PDE, same-pairing-group, same-seed initial hashes differ')
                    initial_hashes[key] = init
                checkpoint = case_folder / 'checkpoint.pt'
                if checkpoint.exists():
                    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
                    if state.get('config_id') != cfg['config_id']:
                        raise ValueError('Checkpoint configuration does not match the frozen plan')
                    engine.load_checkpoint_state(state)
                    attempt['resumed_checkpoint'] = str(checkpoint)
                elif prior and prior.get('cost', {}).get('paid_updates', 0):
                    raise RuntimeError('Paid work exists without a resumable checkpoint; do not reset its budget')
                attempt['paid_before'] = int(engine.cost.get('paid_updates', 0))
                if prior and prior.get('cost', {}).get('paid_updates', 0) > attempt['paid_before']:
                    raise RuntimeError('Saved charged work exceeds checkpoint; exact continuation refused')
                write_json(attempt_path, attempt)
                remaining_seconds = None
                if wall_limit is not None:
                    remaining_seconds = max(0., wall_limit - 20. - (time.perf_counter() - started))
                row = run_one_budget(engine, case_folder, checkpoint_every=1000,
                                     stop_requested=stop_requested, time_limit=remaining_seconds)
                row = normalize_result(row, cfg, engine)
                row['initial_parameter_hash'], row['initial_data_hash'] = init
            except Exception:
                error = traceback.format_exc()
                (case_folder / f'error_attempt_{attempt_number:04d}.txt').write_text(error, encoding='utf-8')
                row = normalize_result(dict(execution_status='failed', stop_reason='exception',
                                            evaluation_valid=False, error=error,
                                            cost=dict(getattr(engine, 'cost', {}))), cfg, engine)
                if engine is not None and init is not None:
                    row['initial_parameter_hash'], row['initial_data_hash'] = init
                print('FAILED; recorded and continuing other predeclared cases.', flush=True)
            attempt.update(finished_at=utc_now(), execution_status=row['execution_status'],
                           paid_after=row.get('cost', {}).get('paid_updates'),
                           invocation_seconds=time.perf_counter() - arm_started)
            if attempt['paid_before'] is not None and attempt['paid_after'] is not None:
                attempt['paid_this_invocation'] = max(0, attempt['paid_after'] - attempt['paid_before'])
            write_json(attempt_path, attempt)
            # Include initialization, evaluation and persistence across every
            # closed invocation, rather than labeling only the last segment as
            # the total cost of a resumed experiment.
            known_attempts = [read_json(p) for p in attempts_folder.glob('*.json')]
            durations = [a.get('invocation_seconds') for a in known_attempts]
            row['last_invocation_seconds'] = attempt['invocation_seconds']
            row['total_seconds'] = (sum(durations) if all(isinstance(v, (int, float))
                                   and math.isfinite(v) for v in durations) else None)
            row['total_seconds_scope'] = 'sum of recorded attempt wall times, including engine initialization; unknown hard-crash intervals are not invented'
            row.update(case_dir=str(case_folder), attempts=attempt_number, last_attempt=attempt_number,
                       updated_at=utc_now())
            write_json(prior_path, row)
            refresh_summary(folder, manifest)
            del engine
            if args.device == 'cuda':
                torch.cuda.empty_cache()
            if row['execution_status'] == 'paused':
                break
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if break_signal:
            signal.signal(break_signal, old_break)
        summary = refresh_summary(folder, manifest)
        write_json(folder / 'last_invocation.json', dict(finished_at=utc_now(),
                   elapsed_seconds=time.perf_counter() - started, completed=summary['completed'],
                   pause_requested=stop_requested(), stage=stage))
        try:
            from report_suite import create_report
            create_report(folder)
        finally:
            lock_path.unlink(missing_ok=True)
    print('Report: ' + str(folder / 'report.html'), flush=True)
    stage_complete = all(is_complete(row, cfg) for row, cfg in zip(summary['records'], manifest['plan'])
                         if cfg['method'] in stage_methods)
    paused = any(row.get('execution_status') == 'paused' for row in summary['records']
                 if row['method'] in stage_methods)
    return 0 if stage_complete or stop_requested() or paused else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'smoke', 'benchmark', 'run', 'resume', 'report', 'pause'))
    parser.add_argument('--suite', default='complete')
    parser.add_argument('--stage', choices=('all', 'internal', 'literature', 'enhanced'))
    parser.add_argument('--pdes', nargs='+', default=list(DEFAULT_PDES))
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--order-seed', type=int, default=20261025)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--campaign', type=Path)
    parser.add_argument('--hard-seconds', type=float, default=1200.)
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    args.requested_command = args.command
    if args.check_only:
        args.command = 'check'
    if args.seeds and (len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds)):
        parser.error('Seeds must be distinct unsigned 32-bit integers')
    if args.steps is not None and args.steps < 1:
        parser.error('Steps must be positive')
    if not math.isfinite(args.hard_seconds) or not 20 <= args.hard_seconds <= 1200:
        parser.error('Short-test hard limit must be between 20 and 1200 seconds')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == 'check':
        plan = make_plan(args)
        import torch
        import training_engine
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; no training started')
        show_plan(plan, 'check only; no model updates')
        print(json.dumps(environment(args.device), ensure_ascii=False), flush=True)
        print('CHECK OK. No experiment started.', flush=True)
        return 0
    if args.command in ('report', 'pause'):
        folder = args.campaign.resolve() if args.campaign else latest_campaign(args.output, prefer_formal=args.command == 'pause')
        if args.command == 'pause':
            manifest = read_json(folder / 'manifest.json')
            if manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('recipe_protocol') != RECIPE_PROTOCOL:
                raise ValueError('Legacy campaign is already paused and read-only; start a new campaign for fresh runs.')
            (folder / 'STOP').write_text(utc_now(), encoding='utf-8')
            print('Pause requested: ' + str(folder), flush=True)
        else:
            from report_suite import create_report
            analysis = create_report(folder)
            report_path = Path(analysis.get('report_path', folder / 'report.html'))
            print('Report: ' + str(report_path), flush=True)
            if os.name == 'nt':
                os.startfile(report_path)
        return 0
    return run_campaign(args)


if __name__ == '__main__':
    raise SystemExit(main())
