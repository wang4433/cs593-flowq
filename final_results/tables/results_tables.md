# Final results: BC vs DSRL vs dual RL on frozen flow-matching BC policies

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

| Task | BC | DSRL | Dual | Dual, correction only | dual_aware | dual_aware, correction only |
|---|---|---|---|---|---|---|
| Can | 0.610 | 0.725 | 0.765 | 0.760 | pending | pending |
| Lift | 0.495 | 0.577 | 0.525 | 0.495 | pending | pending |
| Square | 0.735 | 0.797 | 0.777 | 0.752 | pending | pending |

## Robomimic, image observations (success rate)

Image Square's BC differs between GPU types (0.36 on A30); compare within a row only.

| Task (noise restraint) | BC | DSRL | dual_aware | dual_aware, correction only |
|---|---|---|---|---|
| Can (KL 3) | 0.745 | 0.743 | 0.752 | 0.768 |
| Can (KL 0.1) | 0.740 | 0.750 | 0.785 | 0.792 |
| Square (KL 3) | 0.360 | 0.353 | 0.355 | 0.340 |
| Lift (KL 0.1) | pending | pending | pending | pending |

## Light tasks: PushT and D4RL (KL 0.03)

PushT and PointMaze U-Maze: mean return (no PushT run reaches success; every U-Maze run always succeeds).
Others: D4RL normalized score (success rate).

| Task | BC | DSRL | Dual | Dual, correction only | dual_aware | dual_aware, correction only | Gated |
|---|---|---|---|---|---|---|---|
| PushT | 35.9 | 31.8 | 28.7 | 41.5 | 30.5 | 30.7 | 36.7 |
| PointMaze U-Maze | 105.3 | 161.8 | 179.6 | 112.2 | 178.8 | 115.9 | 159.3 |
| PointMaze medium | 2.0 (0.600) | 65.6 (0.567) | 62.0 (0.500) | 5.6 (0.667) | 77.6 (0.700) | 8.1 (0.827) | 63.2 (0.560) |
| Adroit pen | 36.1 (0.580) | 38.8 (0.640) | 40.7 (0.653) | 34.1 (0.667) | 43.2 (0.593) | 40.5 (0.740) | 39.7 (0.600) |
| Adroit door | 0.2 (0.000) | 0.1 (0.000) | 0.2 (0.000) | 0.2 (0.000) | 0.2 (0.000) | 0.2 (0.000) | 0.1 (0.000) |

## Steps per success (lower = faster)

| Task | Method | Steps |
|---|---|---|
| Can | BC | 119 |
| Can | DSRL | 117 |
| Can | Dual | 110 |
| Can | dual_aware | pending |
| Lift | BC | 57 |
| Lift | DSRL | 51 |
| Lift | Dual | 43 |
| Lift | dual_aware | pending |
| Square | BC | 168 |
| Square | DSRL | 155 |
| Square | Dual | 146 |
| Square | dual_aware | pending |
| Can (KL 3) | BC | 164 |
| Can (KL 3) | DSRL | 165 |
| Can (KL 3) | dual_aware | 157 |
| Can (KL 0.1) | BC | 164 |
| Can (KL 0.1) | DSRL | 156 |
| Can (KL 0.1) | dual_aware | 152 |
| Square (KL 3) | BC | 225 |
| Square (KL 3) | DSRL | 229 |
| Square (KL 3) | dual_aware | 208 |
| Lift (KL 0.1) | BC | pending |
| Lift (KL 0.1) | DSRL | pending |
| Lift (KL 0.1) | dual_aware | pending |

## Paired comparisons (same held-out starts)

| Domain | Task | Comparison | Starts solved only by first / only by second | p (sign test) | Steps on starts both solve (first - second) |
|---|---|---|---|---|---|
| Robomimic (state) | Can | Dual vs DSRL | 89 / 65 | 0.063 | -7.0 ± 0.6 |
| Robomimic (state) | Can | DSRL vs BC | 89 / 20 | 0.000 | -1.6 ± 0.6 |
| Robomimic (state) | Can | Dual vs BC | 141 / 48 | 0.000 | -8.3 ± 0.8 |
| Robomimic (state) | Lift | Dual vs DSRL | 78 / 109 | 0.028 | -7.1 ± 1.3 |
| Robomimic (state) | Lift | DSRL vs BC | 71 / 22 | 0.000 | -3.7 ± 1.3 |
| Robomimic (state) | Lift | Dual vs BC | 102 / 84 | 0.212 | -13.1 ± 2.5 |
| Robomimic (state) | Square | Dual vs DSRL | 58 / 70 | 0.331 | -6.8 ± 2.6 |
| Robomimic (state) | Square | DSRL vs BC | 72 / 35 | 0.000 | -12.9 ± 3.2 |
| Robomimic (state) | Square | Dual vs BC | 95 / 70 | 0.061 | -19.7 ± 3.6 |
| Robomimic (image) | Can (KL 3) | dual_aware vs DSRL | 42 / 37 | 0.653 | -11.9 ± 1.7 |
| Robomimic (image) | Can (KL 3) | DSRL vs BC | 26 / 27 | 1.000 | +1.9 ± 1.1 |
| Robomimic (image) | Can (KL 3) | dual_aware vs BC | 44 / 40 | 0.744 | -9.8 ± 1.6 |
| Robomimic (image) | Can (KL 0.1) | dual_aware vs DSRL | 56 / 35 | 0.035 | -7.0 ± 1.4 |
| Robomimic (image) | Can (KL 0.1) | DSRL vs BC | 45 / 39 | 0.586 | -9.3 ± 1.5 |
| Robomimic (image) | Can (KL 0.1) | dual_aware vs BC | 69 / 42 | 0.013 | -16.8 ± 1.7 |
| Robomimic (image) | Square (KL 3) | dual_aware vs DSRL | 58 / 57 | 1.000 | -21.9 ± 4.3 |
| Robomimic (image) | Square (KL 3) | DSRL vs BC | 44 / 48 | 0.755 | -4.9 ± 3.4 |
| Robomimic (image) | Square (KL 3) | dual_aware vs BC | 57 / 60 | 0.853 | -18.8 ± 4.1 |
| Light (PushT, D4RL) | PushT | dual_aware vs DSRL | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | PushT | Dual vs DSRL | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | PushT | dual_aware vs Dual | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | PushT | DSRL vs BC | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | PushT | Dual vs BC | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | PushT | dual_aware vs BC | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | PushT | Gated vs DSRL | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | PointMaze U-Maze | dual_aware vs DSRL | 0 / 0 | 1.000 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze U-Maze | Dual vs DSRL | 0 / 0 | 1.000 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze U-Maze | dual_aware vs Dual | 0 / 0 | 1.000 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze U-Maze | DSRL vs BC | 0 / 0 | 1.000 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze U-Maze | Dual vs BC | 0 / 0 | 1.000 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze U-Maze | dual_aware vs BC | 0 / 0 | 1.000 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze U-Maze | Gated vs DSRL | 0 / 0 | 1.000 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze medium | dual_aware vs DSRL | 30 / 10 | 0.002 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze medium | Dual vs DSRL | 16 / 26 | 0.164 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze medium | dual_aware vs Dual | 31 / 1 | 0.000 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze medium | DSRL vs BC | 35 / 40 | 0.644 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze medium | Dual vs BC | 32 / 47 | 0.115 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze medium | dual_aware vs BC | 44 / 29 | 0.101 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | PointMaze medium | Gated vs DSRL | 9 / 10 | 1.000 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | Adroit pen | dual_aware vs DSRL | 14 / 21 | 0.311 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | Adroit pen | Dual vs DSRL | 17 / 15 | 0.860 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | Adroit pen | dual_aware vs Dual | 9 / 18 | 0.122 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | Adroit pen | DSRL vs BC | 30 / 21 | 0.262 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | Adroit pen | Dual vs BC | 25 / 14 | 0.108 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | Adroit pen | dual_aware vs BC | 24 / 22 | 0.883 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | Adroit pen | Gated vs DSRL | 13 / 19 | 0.377 | +0.0 ± 0.0 |
| Light (PushT, D4RL) | Adroit door | dual_aware vs DSRL | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | Adroit door | Dual vs DSRL | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | Adroit door | dual_aware vs Dual | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | Adroit door | DSRL vs BC | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | Adroit door | Dual vs BC | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | Adroit door | dual_aware vs BC | 0 / 0 | 1.000 | n/a |
| Light (PushT, D4RL) | Adroit door | Gated vs DSRL | 0 / 0 | 1.000 | n/a |

Full numbers: results.csv (incl. per-seed successes, returns, sources) and tables/paired_comparisons.csv.
Behaviour videos and filmstrips: media/ (scripts/render_media.sh). Regenerate this file: python3 scripts/build_results.py
