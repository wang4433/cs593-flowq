"""Build final_results/tables/results_tables.md and final_results/tables/*.csv from the runs' held-out evaluations.

Main results: BC, DSRL and Dual RL. Dual = DSRL steering plus a bounded flow correction trained on candidates
decoded from the noise the steering policy actually uses (code and config name: dual_aware, `candidates: actor`).
Appendix A: the earlier dual version (correction trained on N(0, I) noise, `candidates: prior`) and Gated (light
tasks). "Correction only" = a dual run's corrected flow with random noise and no steering.
Every number is a held-out evaluation in the source job; within a job all methods share BC, starts and noise.
Re-run any time from the repo root: python3 final_results/scripts/build_results.py (missing runs show as 'pending').
"""
import csv
import json
import statistics as st
from math import comb
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2]/'runs'   # <repo>/runs
OUT = Path(__file__).resolve().parents[1]


def arms(dsrl_job, dual_job, dual_dir='dual', dsrl_dir='dsrl'):
    """(label, source dir, method dir in that dir, arm) for BC, DSRL, Dual and Dual's correction alone."""
    return [('BC', dsrl_job, dsrl_dir, 'bc'), ('DSRL', dsrl_job, dsrl_dir, 'dsrl'),
            ('Dual', dual_job, dual_dir, 'dsrl'), ('Dual, correction only', dual_job, dual_dir, 'reshaped')]


# Robomimic state, beta = 3; success reward (+40), sampled-gripper scoring; 3 seeds x 200 held-out starts.
# Dual's jobs reused the DSRL runs of the first job (same config, flow and held-out protocol).
STATE = {'Can (β = 3)': arms('chunk_rl_12711426', 'chunk_rl_12829103'),
         'Lift (β = 3)': arms('chunk_rl_12764882', 'chunk_rl_12829104'),
         'Square (β = 3)': arms('chunk_rl_12726860', 'chunk_rl_12829105')}
# Robomimic image; ReinFlow image ReFlow BC (Lift: trained by us with ReinFlow's recipe); 3 seeds x 200 starts.
IMAGE = {'Can (β = 3)': arms('img_rl_12803904_can', 'img_rl_12803904_can', 'dual_aware'),
         'Can (β = 0.1)': arms('img_rl_12813854_can', 'img_rl_12813854_can', 'dual_aware_kl01', 'dsrl_kl01'),
         'Square (β = 3)': arms('img_rl_12803905_square', 'img_rl_12803905_square', 'dual_aware'),
         'Square (β = 0.1)': arms('img_rl_12829315_square', 'img_rl_12829315_square', 'dual_aware_kl01', 'dsrl_kl01'),
         'Lift (β = 0.1)': arms('img_rl_12829207_lift', 'img_rl_12829207_lift', 'dual_aware_kl01', 'dsrl_kl01')}
# Light tasks; beta = 0.03; 3 seeds x 50 starts. Jobs: base (BC, DSRL, earlier dual), gated, Dual.
LIGHT_JOBS = {'PushT': ('pusht', '12797031', '12798719', '12799619'),
              'PointMaze U-Maze': ('pointmaze', '12797032', '12798720', '12799620'),
              'PointMaze medium': ('pointmaze_medium', '12797741', '12798721', '12799621'),
              'Adroit pen': ('pen_human', '12797742', '12798722', '12799622'),
              'Adroit door': ('door_human', '12797743', '12798723', '12799623')}
LIGHT_REF = {'PointMaze medium': (17.66, 361.05), 'Adroit pen': (137.93, 8820.51), 'Adroit door': (-45.81, 2940.58)}
LIGHT = {name: arms(f'light_{t}_{b}', f'light_{t}_{a}', 'dual_aware') for name, (t, b, g, a) in LIGHT_JOBS.items()}

# Appendix A: the earlier dual version (prior-noise candidates) next to Dual, and Gated (light tasks).
EARLIER_STATE = {task: [('BC', old, 'dsrl', 'bc'), ('DSRL', old, 'dsrl', 'dsrl'),
                        ('Earlier dual', old, 'dual', 'dsrl'), ('Earlier dual, correction only', old, 'dual', 'reshaped'),
                        ('Dual', new, 'dual', 'dsrl')]
                 for task, old, new in (('Can (β = 3)', 'chunk_rl_12711426', 'chunk_rl_12829103'),
                                        ('Lift (β = 3)', 'chunk_rl_12764882', 'chunk_rl_12829104'),
                                        ('Square (β = 3)', 'chunk_rl_12726860', 'chunk_rl_12829105'))}
EARLIER_LIGHT = {name: [('BC', f'light_{t}_{b}', 'dsrl', 'bc'), ('DSRL', f'light_{t}_{b}', 'dsrl', 'dsrl'),
                        ('Earlier dual', f'light_{t}_{b}', 'dual', 'dsrl'),
                        ('Earlier dual, correction only', f'light_{t}_{b}', 'dual', 'reshaped'),
                        ('Dual', f'light_{t}_{a}', 'dual_aware', 'dsrl'), ('Gated', f'light_{t}_{g}', 'gated', 'dsrl')]
                 for name, (t, b, g, a) in LIGHT_JOBS.items()}

MAIN_PAIRS = (('Dual', 'DSRL'), ('DSRL', 'BC'), ('Dual', 'BC'), ('Dual, correction only', 'Dual'))
APPENDIX_PAIRS = (('Earlier dual', 'DSRL'), ('Dual', 'Earlier dual'), ('Gated', 'DSRL'))


def episodes(src, method, arm):
    """Per-seed episode lists, or None if any seed's held-out file is missing."""
    out = []
    for s in range(3):
        p = RUNS/src/f'{method}_s{s}'/'heldout.json'
        if not p.exists():
            return None
        out.append(json.loads(p.read_text())[arm]['episodes'])
    return out


def sign_p(a, b):
    n, k = a+b, min(a, b)
    return min(1., 2*sum(comb(n, i) for i in range(k+1))/2**n) if n else 1.


def row(eps, ref=None):
    flat = [e for seed in eps for e in seed]
    steps = [e['steps'] for e in flat if e['success']]
    r = dict(success=sum(e['success'] for e in flat)/len(flat), per_seed='/'.join(str(sum(e['success'] for e in s)) for s in eps),
             episodes=len(flat), mean_return=st.mean(e['return_sum'] for e in flat), steps_per_success=st.mean(steps) if steps else None)
    if ref:
        r['normalized'] = 100*(r['mean_return']-ref[0])/(ref[1]-ref[0])
    return r


def paired(a, b):
    """a vs b on the same starts: starts only a solves, only b solves, sign-test p, mean steps diff on both-solved,
    mean return diff."""
    g = l = 0; ds, dr = [], []
    for sa, sb in zip(a, b):
        for x, y in zip(sa, sb):
            g += x['success'] and not y['success']; l += y['success'] and not x['success']
            if x['success'] and y['success']:
                ds.append(x['steps']-y['steps'])
            dr.append(x['return_sum']-y['return_sum'])
    se = lambda d: st.stdev(d)/len(d)**.5 if len(d) > 1 else float('nan')
    return dict(only_first=g, only_second=l, p=sign_p(g, l), steps_diff=st.mean(ds) if ds else None,
                steps_se=se(ds) if ds else None, return_diff=st.mean(dr), return_se=se(dr))


def fmt(x, d=3):
    return 'pending' if x is None else (f'{x:.{d}f}' if isinstance(x, float) else str(x))


def build(section, domain, spec, comparisons, refs=None):
    rows, pairs = [], []
    for task, task_arms in spec.items():
        ref = (refs or {}).get(task)
        data = {label: episodes(src, m, arm) for label, src, m, arm in task_arms}
        for label, src, m, arm in task_arms:
            e = data[label]
            r = row(e, ref) if e else {}
            rows.append(dict(section=section, domain=domain, task=task, method=label, source=f'runs/{src}/{m}_s*', **r))
        for a, b in comparisons:
            if data.get(a) and data.get(b):
                pairs.append(dict(section=section, domain=domain, task=task, comparison=f'{a} vs {b}', **paired(data[a], data[b])))
    return rows, pairs


def md_table(rows, task_col='Task', light=False):
    tasks = list(dict.fromkeys(r['task'] for r in rows))
    methods = list(dict.fromkeys(r['method'] for r in rows))
    lines = [f'| {task_col} | ' + ' | '.join(methods) + ' |', '|---|' + '---|'*len(methods)]
    for t in tasks:
        cells = []
        for m in methods:
            r = next((x for x in rows if x['task'] == t and x['method'] == m), None)
            if r is None or 'success' not in r:
                cells.append('pending' if r is not None else '')
            elif light and t in ('PushT', 'PointMaze U-Maze'):
                cells.append(f"{r['mean_return']:.1f}")
            elif light and 'normalized' in r:
                cells.append(f"{r['normalized']:.1f} ({r['success']:.3f})")
            else:
                cells.append(f"{r['success']:.3f}")
        lines.append(f'| {t} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def md_steps(rows):
    """Steps per successful episode, tasks x methods (corrections alone omitted)."""
    rows = [r for r in rows if 'correction' not in r['method']]
    tasks = list(dict.fromkeys(r['task'] for r in rows))
    methods = list(dict.fromkeys(r['method'] for r in rows))
    lines = ['| Task | ' + ' | '.join(methods) + ' |', '|---|' + '---|'*len(methods)]
    for t in tasks:
        cells = [fmt(next((r.get('steps_per_success') for r in rows if r['task'] == t and r['method'] == m), None), 0)
                 for m in methods]
        lines.append(f'| {t} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def md_pairs(pairs, measure='steps'):
    """measure 'steps': mean step difference on starts both solve (robomimic); 'return': mean return difference
    over all episodes (light tasks, whose episodes run to the time limit, so steps carry no information)."""
    col = ('Steps on starts both solve (first − second)' if measure == 'steps'
           else 'Return difference, all episodes (first − second)')
    lines = [f'| Task | Comparison | Starts solved only by first / only by second | p (sign test) | {col} |',
             '|---|---|---|---|---|']
    for p in pairs:
        if measure == 'steps':
            s = 'n/a' if p['steps_diff'] is None else f"{p['steps_diff']:+.1f} ± {p['steps_se']:.1f}"
        else:
            s = f"{p['return_diff']:+.2f} ± {p['return_se']:.2f}"
        lines.append(f"| {p['task']} | {p['comparison']} | {p['only_first']} / {p['only_second']} | {p['p']:.3f} | {s} |")
    return '\n'.join(lines)


def main():
    (OUT/'tables').mkdir(parents=True, exist_ok=True)
    parts = {}
    for key, section, domain, spec, comparisons, refs in (
            ('state', 'main', 'Robomimic (state)', STATE, MAIN_PAIRS, None),
            ('image', 'main', 'Robomimic (image)', IMAGE, MAIN_PAIRS, None),
            ('light', 'main', 'Light (PushT, D4RL)', LIGHT, MAIN_PAIRS, LIGHT_REF),
            ('a_state', 'appendix A', 'Robomimic (state)', EARLIER_STATE, APPENDIX_PAIRS, None),
            ('a_light', 'appendix A', 'Light (PushT, D4RL)', EARLIER_LIGHT, APPENDIX_PAIRS, LIGHT_REF)):
        parts[key] = build(section, domain, spec, comparisons, refs)
    all_rows = [r for rows, _ in parts.values() for r in rows]
    all_pairs = [p for _, pairs in parts.values() for p in pairs]
    keys = ['section', 'domain', 'task', 'method', 'success', 'per_seed', 'episodes', 'mean_return', 'normalized',
            'steps_per_success', 'source']
    with open(OUT/'tables/results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); [w.writerow(r) for r in all_rows]
    with open(OUT/'tables/paired_comparisons.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_pairs[0]) if all_pairs else ['section']); w.writeheader(); [w.writerow(p) for p in all_pairs]
    text = f"""# Final results: BC vs DSRL vs Dual RL on frozen flow-matching BC policies

Methods. **BC**: the frozen flow-matching BC policy (random noise). **DSRL**: learns which noise to feed the frozen
BC flow. **Dual**: DSRL steering plus a bounded, learned correction of the flow, trained on candidates decoded from
the noise the steering policy actually uses (code/config name `dual_aware`). "Dual, correction only" = Dual's
corrected flow with random noise and no steering. Appendix A: the earlier dual version and the gated correction.

Evaluation. Held-out starts: robomimic 3 training seeds x 200 starts (seeds 60000-60199) per method; light tasks
3 x 50. Within each job every method is evaluated on the same starts and noise, and BC is re-evaluated alongside.
Robomimic success reward (+40, gamma 0.997). β = weight of the KL restraint of the noise policy; robomimic state
uses β = 3, light tasks β = 0.03.

## Robomimic, state observations (success rate, β = 3)

{md_table(parts['state'][0])}

## Robomimic, image observations (success rate)

Image Square's BC differs between GPU types (0.36 on A30, 0.40 on A100); compare within a row only.

{md_table(parts['image'][0])}

## Light tasks: PushT and D4RL (β = 0.03)

PushT and PointMaze U-Maze: mean return (no PushT run reaches success; every U-Maze run always succeeds).
Others: D4RL normalized score (success rate).

{md_table(parts['light'][0], light=True)}

## Steps per successful episode, robomimic (lower = faster)

State:

{md_steps(parts['state'][0])}

Image:

{md_steps(parts['image'][0])}

## Paired comparisons on the same held-out starts

### Robomimic, state

{md_pairs(parts['state'][1])}

### Robomimic, image

{md_pairs(parts['image'][1])}

### Light tasks

{md_pairs(parts['light'][1], 'return')}

## Appendix A: earlier dual version and gated correction

**Earlier dual**: the correction trained on candidates from random N(0, I) noise rather than the steering policy's
noise (config `candidates: prior`). **Gated** (light tasks): DSRL plus an action correction executed only where both
critics agree it helps.

### Robomimic, state (β = 3)

{md_table(parts['a_state'][0])}

Steps per success:

{md_steps(parts['a_state'][0])}

{md_pairs(parts['a_state'][1])}

### Light tasks (β = 0.03)

{md_table(parts['a_light'][0], light=True)}

{md_pairs(parts['a_light'][1], 'return')}

Full numbers: tables/results.csv (incl. per-seed successes, returns, sources) and tables/paired_comparisons.csv.
Behaviour videos and filmstrips: media/ (scripts/render_media.sh). Regenerate this file from the repo root:
python3 final_results/scripts/build_results.py
"""
    (OUT/'tables/results_tables.md').write_text(text)
    print(f"wrote {OUT/'tables/results_tables.md'}, {len(all_rows)} rows, {len(all_pairs)} paired comparisons; pending: "
          f"{sum('success' not in r for r in all_rows)}")


if __name__ == '__main__':
    main()
