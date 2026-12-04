# Final results: BC vs DSRL vs Dual RL on frozen flow-matching BC policies

Methods. **BC**: the frozen flow-matching BC policy (random noise). **DSRL**: learns which noise to feed the frozen
BC flow. **Dual**: DSRL steering plus a bounded, learned correction of the flow, trained on candidates decoded from
the noise the steering policy actually uses (code/config name `dual_aware`). "Dual, correction only" = Dual's
corrected flow with random noise and no steering. Appendix A: the earlier dual version and the gated correction.

Evaluation. Held-out starts: robomimic 3 training seeds x 200 starts (seeds 60000-60199) per method; light tasks
3 x 50. Within each job every method is evaluated on the same starts and noise, and BC is re-evaluated alongside.
Robomimic success reward (+40, gamma 0.997). β = weight of the KL restraint of the noise policy; robomimic state
uses β = 3, light tasks β = 0.03.

## Robomimic, state observations (success rate, β = 3)

| Task | BC | DSRL | Dual | Dual, correction only |
|---|---|---|---|---|
| Can (β = 3) | 0.610 | 0.725 | 0.707 | 0.720 |
| Lift (β = 3) | 0.495 | 0.577 | 0.622 | 0.593 |
| Square (β = 3) | 0.735 | 0.797 | 0.777 | 0.750 |

## Robomimic, image observations (success rate)

Image Square's BC differs between GPU types (0.36 on A30, 0.40 on A100); compare within a row only.

| Task | BC | DSRL | Dual | Dual, correction only |
|---|---|---|---|---|
| Can (β = 3) | 0.745 | 0.743 | 0.752 | 0.768 |
| Can (β = 0.1) | 0.740 | 0.750 | 0.785 | 0.792 |
| Square (β = 3) | 0.360 | 0.353 | 0.355 | 0.340 |
| Square (β = 0.1) | 0.400 | 0.360 | 0.390 | 0.350 |
| Lift (β = 0.1) | 0.867 | 0.960 | 0.970 | 0.962 |

## Light tasks: PushT and D4RL (β = 0.03)

PushT and PointMaze U-Maze: mean return (no PushT run reaches success; every U-Maze run always succeeds).
Others: D4RL normalized score (success rate).

| Task | BC | DSRL | Dual | Dual, correction only |
|---|---|---|---|---|
| PushT | 35.9 | 31.8 | 30.5 | 30.7 |
| PointMaze U-Maze | 105.3 | 161.8 | 178.8 | 115.9 |
| PointMaze medium | 2.0 (0.600) | 65.6 (0.567) | 77.6 (0.700) | 8.1 (0.827) |
| Adroit pen | 36.1 (0.580) | 38.8 (0.640) | 43.2 (0.593) | 40.5 (0.740) |
| Adroit door | 0.2 (0.000) | 0.1 (0.000) | 0.2 (0.000) | 0.2 (0.000) |

## Steps per successful episode, robomimic (lower = faster)

State:

| Task | BC | DSRL | Dual |
|---|---|---|---|
| Can (β = 3) | 119 | 117 | 111 |
| Lift (β = 3) | 57 | 51 | 44 |
| Square (β = 3) | 168 | 155 | 142 |

Image:

| Task | BC | DSRL | Dual |
|---|---|---|---|
| Can (β = 3) | 164 | 165 | 157 |
| Can (β = 0.1) | 164 | 156 | 152 |
| Square (β = 3) | 225 | 229 | 208 |
| Square (β = 0.1) | 234 | 218 | 211 |
| Lift (β = 0.1) | 65 | 44 | 40 |

## Paired comparisons on the same held-out starts

### Robomimic, state

| Task | Comparison | Starts solved only by first / only by second | p (sign test) | Steps on starts both solve (first − second) |
|---|---|---|---|---|
| Can (β = 3) | Dual vs DSRL | 70 / 81 | 0.416 | -6.1 ± 0.7 |
| Can (β = 3) | DSRL vs BC | 89 / 20 | 0.000 | -1.6 ± 0.6 |
| Can (β = 3) | Dual vs BC | 124 / 66 | 0.000 | -6.9 ± 0.8 |
| Can (β = 3) | Dual, correction only vs Dual | 18 / 10 | 0.185 | +0.2 ± 0.2 |
| Lift (β = 3) | Dual vs DSRL | 118 / 91 | 0.072 | -6.3 ± 1.1 |
| Lift (β = 3) | DSRL vs BC | 71 / 22 | 0.000 | -3.7 ± 1.3 |
| Lift (β = 3) | Dual vs BC | 143 / 67 | 0.000 | -12.7 ± 2.5 |
| Lift (β = 3) | Dual, correction only vs Dual | 17 / 34 | 0.024 | +1.3 ± 0.7 |
| Square (β = 3) | Dual vs DSRL | 59 / 71 | 0.335 | -12.7 ± 2.6 |
| Square (β = 3) | DSRL vs BC | 72 / 35 | 0.000 | -12.9 ± 3.2 |
| Square (β = 3) | Dual vs BC | 89 / 64 | 0.052 | -23.2 ± 3.5 |
| Square (β = 3) | Dual, correction only vs Dual | 44 / 60 | 0.141 | +6.0 ± 2.3 |

### Robomimic, image

| Task | Comparison | Starts solved only by first / only by second | p (sign test) | Steps on starts both solve (first − second) |
|---|---|---|---|---|
| Can (β = 3) | Dual vs DSRL | 42 / 37 | 0.653 | -11.9 ± 1.7 |
| Can (β = 3) | DSRL vs BC | 26 / 27 | 1.000 | +1.9 ± 1.1 |
| Can (β = 3) | Dual vs BC | 44 / 40 | 0.744 | -9.8 ± 1.6 |
| Can (β = 3) | Dual, correction only vs Dual | 25 / 15 | 0.154 | -0.5 ± 1.0 |
| Can (β = 0.1) | Dual vs DSRL | 56 / 35 | 0.035 | -7.0 ± 1.4 |
| Can (β = 0.1) | DSRL vs BC | 45 / 39 | 0.586 | -9.3 ± 1.5 |
| Can (β = 0.1) | Dual vs BC | 69 / 42 | 0.013 | -16.8 ± 1.7 |
| Can (β = 0.1) | Dual, correction only vs Dual | 35 / 31 | 0.712 | +4.9 ± 1.1 |
| Square (β = 3) | Dual vs DSRL | 58 / 57 | 1.000 | -21.9 ± 4.3 |
| Square (β = 3) | DSRL vs BC | 44 / 48 | 0.755 | -4.9 ± 3.4 |
| Square (β = 3) | Dual vs BC | 57 / 60 | 0.853 | -18.8 ± 4.1 |
| Square (β = 3) | Dual, correction only vs Dual | 37 / 46 | 0.380 | -0.8 ± 2.7 |
| Square (β = 0.1) | Dual vs DSRL | 68 / 50 | 0.117 | -7.4 ± 4.5 |
| Square (β = 0.1) | DSRL vs BC | 46 / 70 | 0.032 | -21.8 ± 4.5 |
| Square (β = 0.1) | Dual vs BC | 59 / 65 | 0.654 | -28.7 ± 4.8 |
| Square (β = 0.1) | Dual, correction only vs Dual | 32 / 56 | 0.014 | +3.2 ± 3.2 |
| Lift (β = 0.1) | Dual vs DSRL | 15 / 9 | 0.307 | -4.9 ± 0.5 |
| Lift (β = 0.1) | DSRL vs BC | 77 / 21 | 0.000 | -21.8 ± 1.3 |
| Lift (β = 0.1) | Dual vs BC | 79 / 17 | 0.000 | -26.9 ± 1.3 |
| Lift (β = 0.1) | Dual, correction only vs Dual | 2 / 7 | 0.180 | +1.4 ± 0.4 |

### Light tasks

| Task | Comparison | Starts solved only by first / only by second | p (sign test) | Return difference, all episodes (first − second) |
|---|---|---|---|---|
| PushT | Dual vs DSRL | 0 / 0 | 1.000 | -1.39 ± 3.34 |
| PushT | DSRL vs BC | 0 / 0 | 1.000 | -4.01 ± 3.23 |
| PushT | Dual vs BC | 0 / 0 | 1.000 | -5.40 ± 3.27 |
| PushT | Dual, correction only vs Dual | 0 / 0 | 1.000 | +0.21 ± 3.22 |
| PointMaze U-Maze | Dual vs DSRL | 0 / 0 | 1.000 | +17.05 ± 1.34 |
| PointMaze U-Maze | DSRL vs BC | 0 / 0 | 1.000 | +56.49 ± 2.80 |
| PointMaze U-Maze | Dual vs BC | 0 / 0 | 1.000 | +73.54 ± 3.09 |
| PointMaze U-Maze | Dual, correction only vs Dual | 0 / 0 | 1.000 | -62.87 ± 3.01 |
| PointMaze medium | Dual vs DSRL | 30 / 10 | 0.002 | +41.23 ± 15.41 |
| PointMaze medium | DSRL vs BC | 35 / 40 | 0.644 | +218.47 ± 18.24 |
| PointMaze medium | Dual vs BC | 44 / 29 | 0.101 | +259.71 ± 17.10 |
| PointMaze medium | Dual, correction only vs Dual | 36 / 17 | 0.013 | -238.58 ± 17.10 |
| Adroit pen | Dual vs DSRL | 14 / 21 | 0.311 | +380.75 ± 430.60 |
| Adroit pen | DSRL vs BC | 30 / 21 | 0.262 | +235.32 ± 414.39 |
| Adroit pen | Dual vs BC | 24 / 22 | 0.883 | +616.07 ± 451.34 |
| Adroit pen | Dual, correction only vs Dual | 26 / 4 | 0.000 | -236.91 ± 443.63 |
| Adroit door | Dual vs DSRL | 0 / 0 | 1.000 | +1.87 ± 0.79 |
| Adroit door | DSRL vs BC | 0 / 0 | 1.000 | -0.70 ± 1.00 |
| Adroit door | Dual vs BC | 0 / 0 | 1.000 | +1.17 ± 1.16 |
| Adroit door | Dual, correction only vs Dual | 0 / 0 | 1.000 | -0.09 ± 0.03 |

## Appendix A: earlier dual version and gated correction

**Earlier dual**: the correction trained on candidates from random N(0, I) noise rather than the steering policy's
noise (config `candidates: prior`). **Gated** (light tasks): DSRL plus an action correction executed only where both
critics agree it helps.

### Robomimic, state (β = 3)

| Task | BC | DSRL | Earlier dual | Earlier dual, correction only | Dual |
|---|---|---|---|---|---|
| Can (β = 3) | 0.610 | 0.725 | 0.765 | 0.760 | 0.707 |
| Lift (β = 3) | 0.495 | 0.577 | 0.525 | 0.495 | 0.622 |
| Square (β = 3) | 0.735 | 0.797 | 0.777 | 0.752 | 0.777 |

Steps per success:

| Task | BC | DSRL | Earlier dual | Dual |
|---|---|---|---|---|
| Can (β = 3) | 119 | 117 | 110 | 111 |
| Lift (β = 3) | 57 | 51 | 43 | 44 |
| Square (β = 3) | 168 | 155 | 146 | 142 |

| Task | Comparison | Starts solved only by first / only by second | p (sign test) | Steps on starts both solve (first − second) |
|---|---|---|---|---|
| Can (β = 3) | Earlier dual vs DSRL | 89 / 65 | 0.063 | -7.0 ± 0.6 |
| Can (β = 3) | Dual vs Earlier dual | 58 / 93 | 0.005 | +1.2 ± 0.8 |
| Lift (β = 3) | Earlier dual vs DSRL | 78 / 109 | 0.028 | -7.1 ± 1.3 |
| Lift (β = 3) | Dual vs Earlier dual | 121 / 63 | 0.000 | +2.2 ± 1.1 |
| Square (β = 3) | Earlier dual vs DSRL | 58 / 70 | 0.331 | -6.8 ± 2.6 |
| Square (β = 3) | Dual vs Earlier dual | 82 / 82 | 1.000 | -6.3 ± 2.7 |

### Light tasks (β = 0.03)

| Task | BC | DSRL | Earlier dual | Earlier dual, correction only | Dual | Gated |
|---|---|---|---|---|---|---|
| PushT | 35.9 | 31.8 | 28.7 | 41.5 | 30.5 | 36.7 |
| PointMaze U-Maze | 105.3 | 161.8 | 179.6 | 112.2 | 178.8 | 159.3 |
| PointMaze medium | 2.0 (0.600) | 65.6 (0.567) | 62.0 (0.500) | 5.6 (0.667) | 77.6 (0.700) | 63.2 (0.560) |
| Adroit pen | 36.1 (0.580) | 38.8 (0.640) | 40.7 (0.653) | 34.1 (0.667) | 43.2 (0.593) | 39.7 (0.600) |
| Adroit door | 0.2 (0.000) | 0.1 (0.000) | 0.2 (0.000) | 0.2 (0.000) | 0.2 (0.000) | 0.1 (0.000) |

| Task | Comparison | Starts solved only by first / only by second | p (sign test) | Return difference, all episodes (first − second) |
|---|---|---|---|---|
| PushT | Earlier dual vs DSRL | 0 / 0 | 1.000 | -3.18 ± 3.37 |
| PushT | Dual vs Earlier dual | 0 / 0 | 1.000 | +1.79 ± 3.33 |
| PushT | Gated vs DSRL | 0 / 0 | 1.000 | +4.88 ± 3.81 |
| PointMaze U-Maze | Earlier dual vs DSRL | 0 / 0 | 1.000 | +17.89 ± 1.52 |
| PointMaze U-Maze | Dual vs Earlier dual | 0 / 0 | 1.000 | -0.84 ± 0.95 |
| PointMaze U-Maze | Gated vs DSRL | 0 / 0 | 1.000 | -2.45 ± 1.23 |
| PointMaze medium | Earlier dual vs DSRL | 16 / 26 | 0.164 | -12.18 ± 17.79 |
| PointMaze medium | Dual vs Earlier dual | 31 / 1 | 0.000 | +53.41 ± 14.15 |
| PointMaze medium | Gated vs DSRL | 9 / 10 | 1.000 | -8.05 ± 10.93 |
| Adroit pen | Earlier dual vs DSRL | 17 / 15 | 0.860 | +160.89 ± 377.97 |
| Adroit pen | Dual vs Earlier dual | 9 / 18 | 0.122 | +219.86 ± 374.18 |
| Adroit pen | Gated vs DSRL | 13 / 19 | 0.377 | +78.73 ± 373.54 |
| Adroit door | Earlier dual vs DSRL | 0 / 0 | 1.000 | +1.97 ± 0.80 |
| Adroit door | Dual vs Earlier dual | 0 / 0 | 1.000 | -0.10 ± 0.10 |
| Adroit door | Gated vs DSRL | 0 / 0 | 1.000 | -0.78 ± 0.80 |

Full numbers: tables/results.csv (incl. per-seed successes, returns, sources) and tables/paired_comparisons.csv.
Behaviour videos and filmstrips: media/ (scripts/render_media.sh). Regenerate this file from the repo root:
python3 final_results/scripts/build_results.py
