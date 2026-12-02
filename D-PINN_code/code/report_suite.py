"""Complete-case, outcome-neutral reports for the frozen multi-PDE queue."""
from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path
import statistics


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def descriptive(values):
    values = [float(v) for v in values if finite(v)]
    return dict(n=len(values), mean=statistics.mean(values) if values else None,
                std=statistics.stdev(values) if len(values) > 1 else None,
                median=statistics.median(values) if values else None,
                minimum=min(values) if values else None, maximum=max(values) if values else None)


def valid_result(row, cfg):
    from run_suite import is_complete
    return is_complete(row, cfg)


def summarize(summary):
    plan = summary['planned']
    records = {(r['pde'], r['profile'], r['method'], r['seed']): r for r in summary['records']}
    groups = {}
    for cfg in plan:
        key = (cfg['pde'], cfg['profile'], cfg['method'])
        row = records.get((*key, cfg['seed']), {})
        groups.setdefault(key, []).append((cfg, row))
    result = []
    for (pde, profile, method), cases in sorted(groups.items()):
        valid = [row for cfg, row in cases if valid_result(row, cfg)]
        bad = [dict(seed=cfg['seed'], status=row.get('execution_status', 'pending'),
                    reason=row.get('stop_reason')) for cfg, row in cases if not valid_result(row, cfg)]
        row = dict(pde=pde, profile=profile, method=method,
                   comparison_family=cases[0][0].get('comparison_family', 'legacy_common_backend'),
                   pairing_group=cases[0][0].get('pairing_group', 'legacy:' + profile),
                   recipe=cases[0][0].get('recipe'),
                   expected_seeds=sorted(cfg['seed'] for cfg, _ in cases),
                   complete=len(valid) == len(cases), valid_count=len(valid), expected_count=len(cases),
                   excluded_from_ranking=bool(bad), missing_or_failed=bad,
                   failure_count=sum(r.get('execution_status') == 'failed' for _, r in cases),
                   completed_below_cap_count=sum(not r.get('budget_satisfied') for r in valid))
        for metric in ('relative_l2', 'rmse', 'max_absolute_error', 'final_time_l2'):
            row[metric] = descriptive((r.get('test') or {}).get(metric) for r in valid)
        row['training_seconds'] = descriptive(r.get('training_seconds') for r in valid)
        row['total_seconds'] = descriptive(r.get('total_seconds') for r in valid)
        row['retained_updates'] = descriptive(r.get('retained_updates') for r in valid)
        row['paid_updates'] = descriptive(r.get('cost', {}).get('paid_updates') for r in valid)
        row['all_observed_training_seconds'] = descriptive(r.get('training_seconds') for _, r in cases)
        result.append(row)
    return result


def paired_ratios(summary):
    """Strict internal pairs only for complete recipes; never rank unequal coverage."""
    groups = summarize(summary)
    records = {(r['pde'], r['profile'], r['method'], r['seed']): r for r in summary['records']}
    cfgs = {(c['pde'], c['profile'], c['method'], c['seed']): c for c in summary['planned']}
    buckets = {}
    pairs = []
    complete_protocol = summary.get('recipe_protocol') == 'complete-recipes-v1'
    for row in groups:
        if complete_protocol and row['comparison_family'] != 'internal':
            continue
        same_profile = [g for g in groups if (g['pde'], g['pairing_group']) == (row['pde'], row['pairing_group'])]
        controls = [g for g in same_profile if g['method'] in ('joint', 'plain_joint', 'enhanced_joint')]
        if len(controls) != 1 or row['method'] == controls[0]['method']:
            continue
        control = controls[0]
        item = dict(pde=row['pde'], profile=row['profile'], method=row['method'],
                    reference=control['method'], complete=False, pairs=[])
        if row['expected_seeds'] != control['expected_seeds'] or not row['complete'] or not control['complete']:
            item['reason'] = 'missing_failed_or_unmatched_seeds'
            pairs.append(item)
            continue
        for seed in row['expected_seeds']:
            key = (row['pde'], row['profile'], row['method'], seed)
            base_key = (row['pde'], row['profile'], control['method'], seed)
            value, base = records[key], records[base_key]
            if (cfgs[key]['max_updates'] != cfgs[base_key]['max_updates']
                    or value.get('cost', {}).get('paid_updates') != base.get('cost', {}).get('paid_updates')
                    or not value.get('initial_parameter_hash') or not value.get('initial_data_hash')
                    or value.get('initial_parameter_hash') != base.get('initial_parameter_hash')
                    or value.get('initial_data_hash') != base.get('initial_data_hash')):
                item['reason'] = 'budget_or_initial_state_mismatch'
                break
            a, b = value['test']['relative_l2'], base['test']['relative_l2']
            if a <= 0 or b <= 0:
                item['reason'] = 'zero_error_ratio_undefined'
                break
            item['pairs'].append(dict(seed=seed, ratio=a / b, log_ratio=math.log(a / b)))
        else:
            item['complete'] = True
            item['geometric_error_ratio'] = math.exp(statistics.mean(p['log_ratio'] for p in item['pairs']))
            item['lower_error_count'] = sum(p['ratio'] < 1 for p in item['pairs'])
            buckets.setdefault((row['profile'], row['method']), []).append(item)
        pairs.append(item)
    macro = []
    for key, rows in sorted(buckets.items()) if not complete_protocol else []:
        expected = {c['pde'] for c in summary['planned'] if (c['profile'], c['method']) == key}
        if {r['pde'] for r in rows} == expected and len(expected) > 1:
            macro.append(dict(profile=key[0], method=key[1], pdes=sorted(expected),
                         geometric_error_ratio=math.exp(statistics.mean(math.log(r['geometric_error_ratio']) for r in rows)),
                         weighting='equal PDE weight; seeds paired within each PDE'))
    return dict(pairs=pairs, macro=macro,
                interpretation='Complete recipes: within-PDE internal matched-backend pairs only. Different external recipes are system comparisons, not scheduler attribution. No cross-coverage overall winner.')


def read_training(path):
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            rows.append(json.loads(line))
        except (ValueError, TypeError):
            # A power loss may leave a partial final line. Preserve the source log.
            continue
    return rows


def plots(folder, summary, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    images = []
    complete_protocol = summary.get('recipe_protocol') == 'complete-recipes-v1'
    facets = ([(pde, 'complete_recipes') for pde in sorted({g['pde'] for g in groups})]
              if complete_protocol else sorted({(g['pde'], g['profile']) for g in groups}))
    for pde, profile in facets:
        selected = [g for g in groups if g['pde'] == pde and (complete_protocol or g['profile'] == profile)]
        width = max(8, len(selected) * .75)
        fig, axes = plt.subplots(1, 2, figsize=(width + 5, 5), constrained_layout=True)
        for index, group in enumerate(selected):
            rows = [r for r in summary['records'] if (r['pde'], r['profile'], r['method']) == (pde, group['profile'], group['method'])]
            configs = {c['seed']: c for c in summary['planned'] if (c['pde'], c['profile'], c['method']) == (pde, group['profile'], group['method'])}
            vals = [(r['test']['relative_l2'], r.get('training_seconds')) for r in rows
                    if r['seed'] in configs and valid_result(r, configs[r['seed']])]
            if vals:
                errors = [v[0] for v in vals]
                axes[0].scatter([index] * len(errors), errors, alpha=.55, s=24)
                axes[0].scatter(index, statistics.median(errors), marker='_', s=220, color='black')
                for error, seconds in vals:
                    if finite(seconds):
                        axes[1].scatter(seconds, error, s=24, alpha=.65)
                times = [v[1] for v in vals if finite(v[1])]
                if times:
                    axes[1].annotate(group['method'], (statistics.median(times), statistics.median(errors)), fontsize=7)
        axes[0].set_xticks(range(len(selected)), [g['method'] + ('' if g['complete'] else ' *') for g in selected], rotation=70, ha='right')
        axes[0].set(ylabel='Relative L2 (log scale)', title='All observed complete cases; black mark = median')
        axes[1].set(xlabel='Training seconds', ylabel='Relative L2', title='Precision and elapsed cost')
        for axis in axes:
            axis.set_yscale('log')
            axis.grid(alpha=.2)
        fig.suptitle(f'{pde} / {profile}; * = incomplete declared seed set')
        name = f'{pde}_{profile}_results.png'
        fig.savefig(folder / name, dpi=130)
        plt.close(fig)
        images.append(name)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        colors = plt.get_cmap('tab20')
        for method_index, group in enumerate(selected):
            rows = [r for r in summary['records'] if (r['pde'], r['profile'], r['method']) == (pde, group['profile'], group['method'])]
            label_used = False
            for row in sorted(rows, key=lambda r: r['seed']):
                case_dir = Path(row.get('case_dir', folder / 'cases' / pde / group['profile'] / group['method'] / f"seed_{row['seed']}"))
                history = read_training(case_dir / 'training.jsonl')
                x, physical, elapsed = [], [], []
                for event in history:
                    cost = event.get('cost') or {}
                    score = event.get('physics_score', (event.get('metrics') or {}).get('score'))
                    if score is None:
                        score = (event.get('audit') or {}).get('score')
                    if score is None:
                        score = (event.get('physics') or {}).get('score')
                    paid = cost.get('paid_updates', event.get('paid_updates'))
                    seconds = event.get('training_seconds', event.get('elapsed_seconds'))
                    if finite(paid) and finite(score) and score > 0:
                        x.append(paid); physical.append(score); elapsed.append(seconds)
                if x:
                    label = group['method'] if not label_used else None
                    line = axes[0].plot(x, physical, alpha=.55, label=label, color=colors(method_index % 20))[0]
                    valid_time = [(t, y) for t, y in zip(elapsed, physical) if finite(t)]
                    if valid_time:
                        axes[1].plot([v[0] for v in valid_time], [v[1] for v in valid_time], alpha=.55, color=line.get_color())
                    label_used = True
        axes[0].set(xlabel='Paid updates', ylabel='Physics control score', title='All recorded seeds; no best-seed selection')
        axes[1].set(xlabel='Cumulative training seconds', ylabel='Physics control score', title='Physics score is not solution error')
        for axis in axes:
            axis.set_yscale('log'); axis.grid(alpha=.2)
        if axes[0].lines:
            axes[0].legend(fontsize=7, ncols=2)
        fig.suptitle(f'{pde} / {profile}')
        name = f'{pde}_{profile}_training.png'
        fig.savefig(folder / name, dpi=130)
        plt.close(fig)
        images.append(name)
        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        for method_index, group in enumerate(selected):
            rows = [r for r in summary['records'] if (r['pde'], r['profile'], r['method']) == (pde, group['profile'], group['method'])]
            label_used = False
            for row in sorted(rows, key=lambda r: r['seed']):
                case_dir = Path(row.get('case_dir', folder / 'cases' / pde / group['profile'] / group['method'] / f"seed_{row['seed']}"))
                points = [(e.get('actual_paid_updates'), (e.get('test') or {}).get('relative_l2'))
                          for e in read_training(case_dir / 'evaluation_curve.jsonl')]
                points.append(((row.get('cost') or {}).get('paid_updates'), (row.get('test') or {}).get('relative_l2')))
                points = sorted({(x, y) for x, y in points if finite(x) and finite(y) and y > 0})
                if points:
                    ax.plot([v[0] for v in points], [v[1] for v in points], marker='o', markersize=3,
                            alpha=.6, color=colors(method_index % 20), label=group['method'] if not label_used else None)
                    label_used = True
        ax.set(xlabel='Actual paid updates at saved evaluation', ylabel='Relative L2', yscale='log',
               title=f'{pde} / {profile}: predeclared checkpoints, all seeds')
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=7, ncols=2)
        name = f'{pde}_{profile}_solution_curve.png'
        fig.savefig(folder / name, dpi=130); plt.close(fig); images.append(name)
    return images


def text_value(value):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.6g}'
    return str(value)


def table(headers, rows):
    escaped = lambda value: html.escape(text_value(value))
    return '<table><thead><tr>' + ''.join('<th>' + escaped(v) + '</th>' for v in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + escaped(v) + '</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def percent(value):
    return f'{100 * value:.4g}%' if finite(value) else '—'


def coverage_status(summary, groups):
    cells = {(g['pde'], g['method']): g for g in groups}
    coverage = []
    for frozen in summary.get('coverage', []):
        row = dict(frozen)
        group = cells.get((row['pde'], row['method']))
        if not row.get('supported', False):
            row.update(status='not_covered', completed=0, expected=0, failed=0)
        elif group is None:
            row.update(status='not_selected', completed=0, expected=0, failed=0)
        else:
            row.update(status='completed' if group['complete'] else 'failed' if group['failure_count'] else 'pending_or_partial',
                       completed=group['valid_count'], expected=group['expected_count'], failed=group['failure_count'])
        coverage.append(row)
    return coverage


def create_report(folder):
    source = Path(folder).resolve()
    summary = json.loads((source / 'campaign_summary.json').read_text(encoding='utf-8'))
    legacy = summary.get('schema_version', 1) < 2
    # Old paused campaigns stay byte-for-byte unchanged, including their reports.
    folder = source.parent.parent / 'reports' / ('legacy_' + source.name) if legacy else source
    folder.mkdir(parents=True, exist_ok=True)
    for row in summary['records']:
        row.setdefault('case_dir', str(source / 'cases' / row['pde'] / row['profile'] / row['method'] / f"seed_{row['seed']}"))
    groups = summarize(summary)
    analysis = dict(groups=groups, paired=paired_ratios(summary), campaign_complete=summary['completed'],
                    mode=summary.get('mode'), winner=None, coverage=coverage_status(summary, groups),
                    report_path=str(folder / 'report.html'), source_campaign=str(source), legacy_readonly_export=legacy,
                    ranking_rule='Within-PDE complete-system comparison; strict paired inference only within internal matching groups. No winner across unequal PDE coverage.')
    from run_suite import write_json
    write_json(folder / 'analysis.json', analysis)
    flat = []
    configs = {(c['pde'], c['profile'], c['method'], c['seed']): c for c in summary['planned']}
    for row in summary['records']:
        cfg = configs.get((row['pde'], row['profile'], row['method'], row['seed']), {})
        test, cost = row.get('test') or {}, row.get('cost') or {}
        result = {k: row.get(k) for k in ('pde', 'profile', 'method', 'seed', 'execution_status', 'budget_satisfied',
                                        'evaluation_valid', 'requested_paid_updates', 'retained_updates',
                                        'training_seconds', 'total_seconds', 'stop_reason', 'attempts')}
        recipe = cfg.get('recipe') or {}
        result.update(protocol_completed=valid_result(row, cfg) if cfg else False,
                      terminal_valid=row.get('terminal_valid'), comparison_family=cfg.get('comparison_family'),
                      pairing_group=cfg.get('pairing_group'), recipe_id=recipe.get('id'),
                      recipe_state=json.dumps(row.get('recipe_state'), ensure_ascii=False),
                      original_recipe_budget=json.dumps(recipe.get('original_budget'), ensure_ascii=False),
                      recipe_limitations=json.dumps(recipe.get('limitations'), ensure_ascii=False))
        result.update({k: test.get(k) for k in ('relative_l2', 'rmse', 'max_absolute_error', 'final_time_l2')})
        for key in ('relative_l2', 'final_time_l2'):
            result[key + '_percent'] = 100 * test[key] if finite(test.get(key)) else None
        for index, value in enumerate(test.get('window_l2', []), 1):
            result[f'window_{index}_l2'] = value
        result.update({f'cost_{k}': v for k, v in cost.items() if not isinstance(v, (dict, list))})
        flat.append(result)
    keys = list(dict.fromkeys(key for row in flat for key in row))
    with (folder / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader(); writer.writerows(flat)
    image_error = None
    try:
        images = plots(folder, summary, groups)
    except Exception as exc:
        images = []
        image_error = str(exc)
    count = sum(g['valid_count'] for g in groups)
    expected = len(summary['planned'])
    if summary.get('smoke'):
        lead = 'Smoke test with reduced budget for pipeline verification only.'
    elif summary.get('benchmark'):
        lead = 'Short benchmark run for timing estimation only.'
    else:
        lead = 'Full protocol comparison up to 30,000 billed updates per run.'
    if legacy:
        lead = 'Read-only summary of legacy protocol records.'
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>D-PINN Benchmark Report</title>
<style>body{font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#203341;max-width:1500px;margin:35px auto;padding:0 24px}table{border-collapse:collapse;width:100%;font-size:12px;margin:18px 0}td,th{border:1px solid #d8e0e6;padding:7px;white-space:nowrap;text-align:left}th{background:#eef4f8}.scroll{overflow:auto}.lead{background:#edf6ff;border-left:4px solid #397eb6;padding:18px}img{max-width:100%;margin:16px 0}.note{color:#526773}</style>
<h1>D-PINN Benchmark Summary</h1>'''
    at_cap = sum(bool(r.get('budget_satisfied')) for r in flat if r['protocol_completed'])
    page += f'<p class="lead">{html.escape(lead)}</p><p>Completed: {count}/{expected} (at cap: {at_cap}, early stop: {count-at_cap}); batch finished: {summary["completed"]}.</p>'
    if legacy:
        page += '<p>Legacy backend results are reported separately from the complete protocol.</p>'
    else:
        page += '<p>Paired comparisons are computed only across matched initializations, shared backends, and identical update budgets.</p>'
    if analysis['coverage']:
        page += '<h2>Protocol Coverage</h2><p>Entries marked not_covered are outside this run scope.</p>'
        page += '<div class="scroll">' + table(['PDE', 'Method', 'Status', 'Done/Planned', 'Failed', 'Note'],
            [[r['pde'], r['method'], r['status'], f"{r['completed']}/{r['expected']}", r['failed'], r.get('reason')]
             for r in analysis['coverage']]) + '</div>'
    summary_rows = []
    for g in groups:
        l2, seconds = g['relative_l2'], g['training_seconds']
        summary_rows.append([g['pde'], g['comparison_family'], g['profile'], g['method'], f"{g['valid_count']}/{g['expected_count']}",
                             'Complete' if g['complete'] else 'Incomplete', g['failure_count'], percent(l2['mean']), percent(l2['std']), percent(l2['median']), g['paid_updates']['median'], seconds['median']])
    page += '<h2>Per-PDE Summary</h2><div class="scroll">' + table(
        ['PDE', 'Tier', 'Backend', 'Method', 'Done/Planned', 'Status', 'Failed', 'Mean L2', 'Std L2', 'Median L2', 'Median Updates', 'Median Time (s)'], summary_rows) + '</div>'
    detail_rows = []
    for r in flat:
        detail_rows.append([r.get(k) for k in ('pde', 'profile', 'method', 'seed', 'execution_status', 'protocol_completed', 'budget_satisfied', 'stop_reason',
                           'cost_paid_updates', 'retained_updates')] + [percent(r.get('relative_l2')), r.get('rmse'), r.get('max_absolute_error'), percent(r.get('final_time_l2')), r.get('training_seconds')])
    page += '<h2>All Scheduled Runs</h2><div class="scroll">' + table(
        ['PDE', 'Backend', 'Method', 'Seed', 'Status', 'Complete', 'At Cap', 'Stop Reason', 'Billed Updates', 'Retained Updates', 'Rel. L2', 'RMSE', 'Max Error', 'Final L2', 'Time (s)'], detail_rows) + '</div>'
    recipe_rows = []
    seen = set()
    for cfg in summary['planned']:
        recipe = cfg.get('recipe') or {}
        key = (cfg['method'], cfg['pde'])
        if not recipe or key in seen:
            continue
        seen.add(key)
        recipe_rows.append([cfg['pde'], cfg['method'], recipe.get('id'), json.dumps(recipe.get('original_budget'), ensure_ascii=False),
                            cfg['max_updates'], json.dumps(recipe.get('limitations'), ensure_ascii=False), json.dumps(recipe.get('sources'), ensure_ascii=False)])
    if recipe_rows:
        page += '<h2>Literature Budgets and Caps</h2><p>Actual update counts are recorded separately from original published budgets.</p><div class="scroll">' + table(
            ['PDE', 'Method', 'Recipe', 'Published Budget', 'Run Cap', 'Notes', 'Source'], recipe_rows) + '</div>'
    page += '<p class="note">Additional evaluation costs are itemized in comparison.csv. Wall-clock timings across runs are descriptive.</p>'
    page += '<p class="note">Relative L2 errors are shown as percentages in HTML; raw ratios are preserved in comparison.csv.</p>'
    page += '<p class="note">Independent audit metrics are evaluated at termination and stored in summary.json.</p>'
    page += '<p class="note">Intermediate checkpoints are for reporting only and are not used for model selection.</p>'
    if analysis['paired']['macro'] and summary.get('mode') == 'run':
        page += '<h2>Cross-PDE Paired Error Ratios</h2><p>Geometric mean paired ratios relative to the shared-backend fixed-collocation baseline.</p>'
        page += table(['Backend', 'Method', 'PDEs', 'Geometric Mean Ratio'], [[r['profile'], r['method'], ', '.join(r['pdes']), r['geometric_error_ratio']] for r in analysis['paired']['macro']])
    if analysis['paired']['pairs']:
        page += '<h2>Matched-Seed Paired Comparisons</h2><p>Computed only over matched initializations and identical update budgets.</p>'
        page += table(['PDE', 'Method', 'Control', 'Complete', 'Geom. Ratio', 'Wins', 'Exclusion Reason'],
            [[r['pde'], r['method'], r['reference'], r['complete'], r.get('geometric_error_ratio'), r.get('lower_error_count'), r.get('reason')]
             for r in analysis['paired']['pairs']])
    page += '<h2>Figures</h2>' + ''.join(f'<img src="{html.escape(name)}" alt="{html.escape(name)}">' for name in images)
    if image_error:
        page += '<p>Figure rendering failed; numerical summaries remain intact: ' + html.escape(image_error) + '</p>'
    if legacy:
        write_json(folder / 'source_summary_snapshot.json', summary)
    page += '<p><a href="comparison.csv">Per-seed CSV</a> · <a href="analysis.json">Paired analysis JSON</a></p></html>'
    (folder / 'report.html').write_text(page, encoding='utf-8')
    return analysis


if __name__ == '__main__':
    import sys
    create_report(Path(sys.argv[1]))
