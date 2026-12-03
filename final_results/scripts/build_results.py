"""Build final_results/tables/results_tables.md and final_results/tables/*.csv from the runs' held-out evaluations.

Methods: BC, DSRL, dual (correction trained on random noise), dual_aware (correction trained on DSRL's noise),
gated (light tasks only), plus each dual's correction alone. All runs use the KL noise restraint.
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

# (label, source dir, method dir prefix in that dir, arm)
ROBOMIMIC_STATE = {   # success reward (+40), KL 3, sampled-gripper scoring; 3 seeds x 200 held-out starts
    'Can':    [('BC', 'chunk_rl_12711426', 'dsrl', 'bc'), ('DSRL', 'chunk_rl_12711426', 'dsrl', 'dsrl'),
               ('Dual', 'chunk_rl_12711426', 'dual', 'dsrl'), ('Dual, correction only', 'chunk_rl_12711426', 'dual', 'reshaped'),
               ('dual_aware', 'chunk_rl_12829103', 'dual', 'dsrl'), ('dual_aware, correction only', 'chunk_rl_12829103', 'dual', 'reshaped')],
    'Lift':   [('BC', 'chunk_rl_12764882', 'dsrl', 'bc'), ('DSRL', 'chunk_rl_12764882', 'dsrl', 'dsrl'),
               ('Dual', 'chunk_rl_12764882', 'dual', 'dsrl'), ('Dual, correction only', 'chunk_rl_12764882', 'dual', 'reshaped'),
               ('dual_aware', 'chunk_rl_12829104', 'dual', 'dsrl'), ('dual_aware, correction only', 'chunk_rl_12829104', 'dual', 'reshaped')],
    'Square': [('BC', 'chunk_rl_12726860', 'dsrl', 'bc'), ('DSRL', 'chunk_rl_12726860', 'dsrl', 'dsrl'),
               ('Dual', 'chunk_rl_12726860', 'dual', 'dsrl'), ('Dual, correction only', 'chunk_rl_12726860', 'dual', 'reshaped'),
               ('dual_aware', 'chunk_rl_12829105', 'dual', 'dsrl'), ('dual_aware, correction only', 'chunk_rl_12829105', 'dual', 'reshaped')],
}
IMAGE = {   # ReinFlow image ReFlow BC (Lift: trained by us with ReinFlow's recipe); 3 seeds x 200 held-out starts
    'Can (KL 3)':    [('BC', 'img_rl_12803904_can', 'dsrl', 'bc'), ('DSRL', 'img_rl_12803904_can', 'dsrl', 'dsrl'),
                      ('dual_aware', 'img_rl_12803904_can', 'dual_aware', 'dsrl'), ('dual_aware, correction only', 'img_rl_12803904_can', 'dual_aware', 'reshaped')],
    'Can (KL 0.1)':  [('BC', 'img_rl_12813854_can', 'dsrl_kl01', 'bc'), ('DSRL', 'img_rl_12813854_can', 'dsrl_kl01', 'dsrl'),
                      ('dual_aware', 'img_rl_12813854_can', 'dual_aware_kl01', 'dsrl'), ('dual_aware, correction only', 'img_rl_12813854_can', 'dual_aware_kl01', 'reshaped')],
    'Square (KL 3)': [('BC', 'img_rl_12803905_square', 'dsrl', 'bc'), ('DSRL', 'img_rl_12803905_square', 'dsrl', 'dsrl'),
                      ('dual_aware', 'img_rl_12803905_square', 'dual_aware', 'dsrl'), ('dual_aware, correction only', 'img_rl_12803905_square', 'dual_aware', 'reshaped')],
    'Square (KL 0.1)': [('BC', 'img_rl_12829315_square', 'dsrl_kl01', 'bc'), ('DSRL', 'img_rl_12829315_square', 'dsrl_kl01', 'dsrl'),
                        ('dual_aware', 'img_rl_12829315_square', 'dual_aware_kl01', 'dsrl'), ('dual_aware, correction only', 'img_rl_12829315_square', 'dual_aware_kl01', 'reshaped')],
    'Lift (KL 0.1)': [('BC', 'img_rl_12829207_lift', 'dsrl_kl01', 'bc'), ('DSRL', 'img_rl_12829207_lift', 'dsrl_kl01', 'dsrl'),
                      ('dual_aware', 'img_rl_12829207_lift', 'dual_aware_kl01', 'dsrl'), ('dual_aware, correction only', 'img_rl_12829207_lift', 'dual_aware_kl01', 'reshaped')],
}
LIGHT_JOBS = {   # base (DSRL + dual), gated, dual_aware jobs; KL 0.03; 3 seeds x 50 held-out starts
    'PushT': ('pusht', '12797031', '12798719', '12799619'), 'PointMaze U-Maze': ('pointmaze', '12797032', '12798720', '12799620'),
    'PointMaze medium': ('pointmaze_medium', '12797741', '12798721', '12799621'), 'Adroit pen': ('pen_human', '12797742', '12798722', '12799622'),
    'Adroit door': ('door_human', '12797743', '12798723', '12799623')}
LIGHT_REF = {'PointMaze medium': (17.66, 361.05), 'Adroit pen': (137.93, 8820.51), 'Adroit door': (-45.81, 2940.58)}
LIGHT = {name: [('BC', f'light_{t}_{b}', 'dsrl', 'bc'), ('DSRL', f'light_{t}_{b}', 'dsrl', 'dsrl'),
                ('Dual', f'light_{t}_{b}', 'dual', 'dsrl'), ('Dual, correction only', f'light_{t}_{b}', 'dual', 'reshaped'),
                ('dual_aware', f'light_{t}_{a}', 'dual_aware', 'dsrl'), ('dual_aware, correction only', f'light_{t}_{a}', 'dual_aware', 'reshaped'),
                ('Gated', f'light_{t}_{g}', 'gated', 'dsrl')]
         for name, (t, b, g, a) in LIGHT_JOBS.items()}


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


def build(domain, spec, refs=None):
    rows, pairs = [], []
    for task, arms in spec.items():
        ref = (refs or {}).get(task)
        data = {label: episodes(src, m, arm) for label, src, m, arm in arms}
        for label, src, m, arm in arms:
            e = data[label]
            r = row(e, ref) if e else {}
            rows.append(dict(domain=domain, task=task, method=label, source=f'runs/{src}/{m}_s*', **r))
        for a, b in (('dual_aware', 'DSRL'), ('Dual', 'DSRL'), ('dual_aware', 'Dual'), ('DSRL', 'BC'), ('Dual', 'BC'),
                     ('dual_aware', 'BC'), ('Gated', 'DSRL')):
            if data.get(a) and data.get(b):
                pairs.append(dict(domain=domain, task=task, comparison=f'{a} vs {b}', **paired(data[a], data[b])))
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


def md_pairs(pairs):
    lines = ['| Domain | Task | Comparison | Starts solved only by first / only by second | p (sign test) | Steps on starts both solve (first - second) |',
             '|---|---|---|---|---|---|']
    for p in pairs:
        s = 'n/a' if p['steps_diff'] is None else f"{p['steps_diff']:+.1f} ± {p['steps_se']:.1f}"
        lines.append(f"| {p['domain']} | {p['task']} | {p['comparison']} | {p['only_first']} / {p['only_second']} | {p['p']:.3f} | {s} |")
    return '\n'.join(lines)


def main():
    (OUT/'tables').mkdir(parents=True, exist_ok=True)
    all_rows, all_pairs, md = [], [], {}
    for domain, spec, refs in (('Robomimic (state)', ROBOMIMIC_STATE, None), ('Robomimic (image)', IMAGE, None),
                               ('Light (PushT, D4RL)', LIGHT, LIGHT_REF)):
        rows, pairs = build(domain, spec, refs)
        all_rows += rows; all_pairs += pairs
        md[domain] = (rows, pairs)
    keys = ['domain', 'task', 'method', 'success', 'per_seed', 'episodes', 'mean_return', 'normalized', 'steps_per_success', 'source']
    with open(OUT/'tables/results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); [w.writerow(r) for r in all_rows]
    with open(OUT/'tables/paired_comparisons.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_pairs[0]) if all_pairs else ['domain']); w.writeheader(); [w.writerow(p) for p in all_pairs]
    steps = lambda dom: '\n'.join(f"| {r['task']} | {r['method']} | {fmt(r.get('steps_per_success'), 0)} |"
                                  for r in md[dom][0] if 'correction' not in r['method'])
    text = f"""# Final results: BC vs DSRL vs dual RL on frozen flow-matching BC policies

Methods. **BC**: the frozen flow-matching BC policy (random noise). **DSRL**: learns which noise to feed the frozen
BC flow. **Dual**: DSRL plus a learned correction of the flow, trained on random-noise candidates. **dual_aware**:
dual whose correction trains on the noise DSRL actually uses. **Gated** (light tasks): DSRL plus a correction of its
final action, executed only where both critics agree. "Correction only" = that method's flow correction with random
noise and no steering. All methods use the KL noise restraint (weights below).

Evaluation. Held-out starts: robomimic 3 training seeds x 200 starts (seeds 60000-60199) per method; light tasks
3 x 50. Within each job every method is evaluated on the same starts and noise, and BC is re-evaluated alongside.
Robomimic success reward (+40, gamma 0.997). KL weight: 3 (robomimic state, image "KL 3"), 0.1 (image "KL 0.1"),
0.03 (light tasks).

## Robomimic, state observations (success rate)

{md_table(md['Robomimic (state)'][0])}

## Robomimic, image observations (success rate)

Image Square's BC differs between GPU types (0.36 on A30); compare within a row only.

{md_table(md['Robomimic (image)'][0], 'Task (noise restraint)')}

## Light tasks: PushT and D4RL (KL 0.03)

PushT and PointMaze U-Maze: mean return (no PushT run reaches success; every U-Maze run always succeeds).
Others: D4RL normalized score (success rate).

{md_table(md['Light (PushT, D4RL)'][0], light=True)}

## Steps per success (lower = faster)

| Task | Method | Steps |
|---|---|---|
{steps('Robomimic (state)')}
{steps('Robomimic (image)')}

## Paired comparisons (same held-out starts)

{md_pairs(all_pairs)}

Full numbers: results.csv (incl. per-seed successes, returns, sources) and tables/paired_comparisons.csv.
Behaviour videos and filmstrips: media/ (scripts/render_media.sh). Regenerate this file: python3 scripts/build_results.py
"""
    (OUT/'tables/results_tables.md').write_text(text)
    print(f"wrote {OUT/'tables/results_tables.md'}, {len(all_rows)} rows, {len(all_pairs)} paired comparisons; pending: "
          f"{sum('success' not in r for r in all_rows)}")


if __name__ == '__main__':
    main()
