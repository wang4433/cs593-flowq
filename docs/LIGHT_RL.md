# Light RL: running BC, DSRL and dual RL on PushT, PointMaze and Adroit

This guide runs the light benchmark pipeline (`flowq/light_rl.py`) on any machine: a GPU
workstation, a laptop (CPU), or a SLURM cluster. It does not need robosuite, robomimic or
anything else from the robomimic experiments. Design details (observations, action
scaling, data splits) are in [LIGHT_BENCHMARKS.md](LIGHT_BENCHMARKS.md).

## What it does

For one task, a run:

1. trains one flow-matching BC policy on the demonstrations (10k updates);
2. for each seed, trains the chosen methods (default DSRL and dual), all runs in parallel:
   - **DSRL** learns which noise to feed the frozen BC flow;
   - **dual RL** is DSRL plus a small learned correction of the flow itself;
   - **gated** is DSRL, unchanged, plus a small correction of its final action that is
     executed only where both critics agree it is better (see below);
3. evaluates every trained run on the same 50 held-out starts (seeds 60000-60049),
   alongside plain BC;
4. writes `comparison.json` with success rate and return per method and seed.

| `TASK` | Environment (Minari dataset) | Demonstrations (train / validation) | Actions | Episode | Success |
|---|---|---|---|---|---|
| `pusht` | `gym_pusht/PushT-v0`, state observations | 186 / 20 episodes | 2, chunks of 4 run open loop | 300 | the task's own flag |
| `pointmaze` | PointMaze U-Maze (`D4RL/pointmaze/umaze-v2`) | ~200k / ~20k steps | 2 | 300 | goal reached at any step |
| `pointmaze_medium` | PointMaze Medium (`D4RL/pointmaze/medium-v2`) | ~200k / ~20k steps | 2 | 600 | goal reached at any step |
| `pen_human` | Adroit pen (`D4RL/pen/human-v2`) | 23 / 2 human episodes | 24 | 200 | target orientation reached at any step |
| `door_human` | Adroit door (`D4RL/door/human-v2`) | 23 / 2 human episodes | 28 | 200 | door opened at any step |

Minari tasks use the dataset's own evaluation environment. Adroit's reward is dense and
much larger than the others' (about 15-45 per step for an expert). Its configs scale the
reward for learning only (`reward_scale`); every reported return is the environment's.

## Files needed

From the repository, either a clone or a copy of these files:

```
flowq/__init__.py  flowq/flow.py  flowq/rl.py  flowq/dsrl.py  flowq/dual.py
flowq/light_data.py  flowq/light_rl.py
configs/*_light.json        (pusht, pointmaze, pointmaze_medium, pen_human, door_human)
scripts/test_light.sh  scripts/submit_light.sh
tests_light/test_light.py
requirements.light.txt
```

`data/`, `runs/` and `.venv-light/` are not in git. Create them as described below, or
copy `data/light/` from a machine that already has it.

## 1. Set up Python

Python 3.10 is what has been tested. Install PyTorch first, choosing the build that
matches your GPU from https://pytorch.org/get-started/locally/. The code was tested with
torch 2.5.1 (CUDA 12.4). RTX 50-series GPUs need a CUDA 12.8 build (PyTorch 2.7 or
newer). For CPU only, the CPU build is enough.

```bash
cd cs593-flowq
python3.10 -m venv .venv-light
.venv-light/bin/python -m pip install --upgrade pip
.venv-light/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # or .../whl/cpu
.venv-light/bin/python -m pip install -r requirements.light.txt
```

`requirements.light.txt` pins gym-pusht, gymnasium, gymnasium-robotics, minari, zarr,
numcodecs, opencv-python and numpy 1.26.4. `requirements.light.lock.txt` is the exact
Gilbreth environment (CUDA 12.4 torch). Use it only to reproduce that machine.

The scripts use `.venv-light/bin/python` when it exists, otherwise `python3`. To use
another interpreter, such as a conda env, set `PY=/path/to/python`.

On Gilbreth, `.venv-light` is instead built on top of the project's CUDA torch:
`.conda/envs/cs593-gpu/bin/python -m venv --system-site-packages .venv-light`, then the
same `pip install -r requirements.light.txt`.

## 2. Get the data

Either copy the prepared data (851 MB for all five tasks, mostly the two PointMaze Minari
datasets; the Minari datasets are also needed at run time, to rebuild the environments):

```bash
rsync -a <machine-with-data>:<repo>/data/light/ data/light/
```

or download and prepare it (needs internet: the PushT zip from the Diffusion Policy
website and the Minari dataset from Hugging Face):

```bash
export SDL_VIDEODRIVER=dummy
for t in pusht pointmaze pointmaze_medium pen_human door_human; do
  .venv-light/bin/python -m flowq.light_data --config configs/${t}_light.json
done
```

Prepare only the tasks you will run: each needs its own `data/light/<task>_h<chunk>.{npz,json}`
and, for Minari tasks, `data/light/minari/<dataset id>/`. The split is seeded (123), so the
same episodes are chosen. Copying the data guarantees identical files. Each `.json`
manifest records the episode IDs, SHA256 hashes and, for Minari tasks, the dataset's
episode length and reference scores. The BC step checks the hash. The smoke test checks
every config in `configs/*_light.json`, so it needs data for all of them.

## 3. Smoke test (a few minutes)

```bash
bash scripts/test_light.sh                 # unit tests on CPU + a few CUDA updates
DEVICE=cpu bash scripts/test_light.sh      # no GPU: unit tests only
```

It runs short real BC and RL training on both tasks and checks environment determinism,
matched initialization of DSRL and dual, data splits and checkpoint reloads. It ends
with `OK` (and `CUDA updates passed` lines with a GPU). Passing shows the pipeline works,
not that RL improves anything.

## 4. Full run

### Plain bash (workstation or laptop)

```bash
TASK=pusht bash scripts/submit_light.sh                       # GPU, seeds 0 1 2
TASK=pointmaze bash scripts/submit_light.sh
TASK=pusht DEVICE=cpu SEEDS="0" bash scripts/submit_light.sh  # CPU, one seed (2 runs)
```

Runs are long, so start them inside `tmux`/`screen` or with
`nohup ... > pusht.log 2>&1 &`. The script prints its settings first. Results go to
`runs/light_<task>_local_<timestamp>/` (override with `OUT=...`).

### SLURM

Submit from the repository root (the job logs go to `logs/`, which must exist). The
`#SBATCH` header targets Gilbreth (`-A rpaleja -p a100-40gb`, 1 GPU, 8 CPUs, 24 GB,
4 h; one job is estimated at under 1.5 h, not yet measured). On another cluster, override account and partition (and `--gres` if GPUs are
requested differently there) on the command line:

```bash
mkdir -p logs
T=$(sbatch --parsable -A <account> -p <partition> scripts/test_light.sh)
sbatch -A <account> -p <partition> --dependency=afterok:$T --export=ALL,TASK=pusht scripts/submit_light.sh
sbatch -A <account> -p <partition> --dependency=afterok:$T --export=ALL,TASK=pointmaze scripts/submit_light.sh
```

Training starts only if the smoke test passes. With SLURM the output directory is
`runs/light_<task>_<job id>/`.

### Options (environment variables, both scripts)

| Variable | Default | Meaning |
|---|---|---|
| `TASK` | required for `submit_light.sh` | `pusht`, `pointmaze`, `pointmaze_medium`, `pen_human` or `door_human` |
| `DEVICE` | `cuda` | `cuda` or `cpu` (Apple MPS is not supported: the code uses float64) |
| `METHODS` | `dsrl dual` | methods to train (`dsrl`, `dual`, `dual_aware`, `gated`, `joint`, `joint_sde`, `joint_sde_reg`, `joint_sde_slow`, `two_stage`, `two_stage_frozen`, `two_stage_alt`, `two_stage_combined`; see `EXPERIMENT_LOG.md`) |
| `SEEDS` | `0 1 2` | training seeds; one run per method and seed, all started at once |
| `FLOW` | (train a new BC) | existing BC checkpoint to reuse, e.g. `runs/light_pusht_X/bc/flow.pt` |
| `BASELINE_RUN` | none | earlier run directory (same BC) whose runs join `comparison.json` |
| `STAGE1_RUN` | none | run directory whose `dsrl_s<seed>/learner.pt` is the fixed stage 1 of `two_stage_frozen` (required for it) |
| `EVAL_WORKERS` | ceil(CPUs / runs) | held-out evaluation processes per run (`submit_light.sh`) |
| `PY` | `.venv-light/bin/python`, else `python3` | Python interpreter |
| `FLOWQ_ROOT` | sbatch submit dir, else the scripts' parent | repository location |
| `OUT` | `runs/light_<task>_<job id or local_timestamp>` | output directory |

All runs of one task (two per seed) run at the same time on one device, one CPU thread
each. Use fewer `SEEDS` on a small machine. The full run time has not been measured yet.

## 5. Running single steps by hand

Run these from the repository root with `export SDL_VIDEODRIVER=dummy`. Output
directories must not exist yet.

```bash
PY=.venv-light/bin/python; CFG=configs/pusht_light.json; R=runs/my_pusht
$PY -m flowq.light_rl bc --config $CFG --out $R/bc --device cuda
$PY -m flowq.light_rl train --config $CFG --flow $R/bc/flow.pt --method dsrl --seed 0 --out $R/dsrl_s0 --device cuda
$PY -m flowq.light_rl train --config $CFG --flow $R/bc/flow.pt --method dual --seed 0 --out $R/dual_s0 --device cuda
# Re-evaluate a saved run (same config file and BC file as in training):
$PY -m flowq.light_rl eval --config $CFG --flow $R/bc/flow.pt --checkpoint $R/dsrl_s0/learner.pt \
    --out $R/dsrl_s0/heldout_again.json --device cuda
```

`train` already ends with the held-out evaluation (`heldout.json`). `--threads N` sets
torch CPU threads (default 1).

## 6. Outputs

```
runs/light_<task>_<id>/
  config.json, source/, packages.txt      config, code and packages actually used
  bc/flow.pt, bc/bc.json, bc.log          BC checkpoint, loss history, data manifest
  {dsrl,dual}_s<seed>/
    warmup.json      BC warmup episodes (hash must match between dsrl and dual of a seed)
    updates.jsonl    learner metrics every 50 updates
    learner.pt       final learner
    heldout.json     held-out evaluation, per episode
    summary.json     run summary, including the evaluation
  {dsrl,dual}_s<seed>.log                 training episodes (return, success)
  comparison.json                         all runs side by side
```

Evaluation arms in `heldout.json`, all on the same 50 starts:

| Arm | Policy |
|---|---|
| `bc` | frozen BC, random noise (the baseline) |
| `dsrl` | the trained policy: learned noise through the run's flow. For a `dsrl_s*` run this is DSRL; for `dual_s*` and `gated_s*` runs it is the full method |
| `reshaped` | dual runs only: corrected flow with random noise (the correction alone) |
| `steer_only` | gated and two-stage runs: the run's own steered action with the correction switched off, same noise as `dsrl` |
| `polish_only` | two-stage runs only: the gated correction applied to BC's random noise (the corrector alone) |

To compare methods, use the `dsrl` arm of each method's runs, with `bc` as the baseline.
For gated runs, `dsrl` vs `steer_only` shows exactly what the correction added or cost,
and `gate_open` / `decisions` count how often it was executed. Each arm reports `success_rate`,
`mean_return` (undiscounted environment return) and per-episode `success`,
`return_sum`, `steps` and `initial_state`.

`comparison.json` has `runs` (those numbers per method and seed, plus
`gate_open_fraction` for gated runs) and `bc_arm_agreement`. For datasets with reference scores (PointMaze medium and Adroit),
each arm also gets `normalized_score`, the standard D4RL scale:
`100 * (return - reference min) / (reference max - reference min)`. The original
`pointmaze` data was prepared before reference scores were recorded, so it has none. The BC arm of a seed's DSRL and dual runs should agree, but for
PushT it is reported rather than required to be bit-identical. PushT rebuilds its pymunk
physics on every reset, and contact handling can differ in the last digits between
processes. Small `max_return_diff` values are expected. Many `success_differs` would be
worth a look.

## 7. Main settings (`configs/<task>_light.json`)

| Key | Value | Meaning |
|---|---|---|
| `dataset` | Minari id (not for PushT) | which D4RL dataset and environment; `pointmaze` defaults to U-Maze |
| `horizon` | 300 (PushT, U-Maze), 600 (Medium), 200 (Adroit) | episode length; must equal the dataset's evaluation env; the learners see time remaining |
| `reward_scale` | 1; Adroit pen 0.0227, door 0.068 | multiplies rewards for learning only (Adroit: `horizon / reference max`, about 1 per step for an expert) |
| `warmup_episodes` | 20 | BC episodes collected before RL |
| `critic_warmup_updates` / `pretrain_updates` | 1000 / 1000 | critic-only, then joint updates on warmup data |
| `online_steps` | 20000 | environment steps of RL |
| `utd` | 1 | updates per chunk decision |
| `eval_episodes` | 50 | held-out episodes (seeds 60000+) |
| `bc` | 3x256 MLP, 10k updates, batch 256, lr 3e-4 | BC flow |
| `learner.kl_beta` | 0.03 | how far DSRL's noise may move from random noise |
| `learner.flow_steps` | 8 | flow integration steps when acting |
| `learner.dual.residual_bound` | 0.5 | cap on each component of the flow correction's velocity |
| `learner.dual.kl_cap` | 1.0 (ramped up over the first 1000 correction updates) | cap on how unevenly the 32 candidates per state are weighted |
| `learner.dual.demo_weight` | 0 | must stay 0 (no demonstration anchor in this runner) |
| `learner.gated.bound` | 0.2 | largest correction per action component (actions are in [-1, 1]) |
| `learner.gated.l2` | 1.0 | penalty on the correction's size, against the critic's value scaled by its mean |
| `learner.gated.margin` | 0 | how much the pessimistic corrected value must beat the optimistic DSRL value |
| `learner.gated.update_every` | 2 | updates of DSRL per update of the correction |

`chunk` must match the prepared data (`pusht_h4`, `pointmaze_h1`). Change settings in a
copy of the config, since re-evaluation requires the exact config a run was trained with.

## The gated method

Dual RL changes the flow that DSRL steers, so the same noise keeps producing different
actions and DSRL's learning is disturbed. `gated` leaves DSRL exactly as it is: its noise
actor and noise critic only ever see the frozen BC flow. After DSRL picks an action `a`,
a small network proposes `a' = clip(a + 0.2*tanh(r(s, a)), -1, 1)`. `a'` is executed only
if the lower of the two critics' values for `a'` exceeds the higher of their values for
`a`. Otherwise DSRL's own action runs. The correction starts at zero (gate closed, so it
starts as plain DSRL) and is trained on the actions DSRL actually picks. TD targets use
the executed next action; DSRL's noise critic still learns `Q(s, decode_BC(z))`.

To add gated runs to a finished (or running) DSRL/dual run and compare on the same BC:

```bash
B=runs/light_pusht_12345
sbatch --export=ALL,TASK=pusht,METHODS=gated,FLOW=$B/bc/flow.pt,BASELINE_RUN=$B scripts/submit_light.sh
```

## Adding another D4RL dataset

The runner accepts any Minari dataset with a bounded continuous action vector and either
plain vector observations or goal-maze observations (`observation` + `desired_goal`).
This covers the PointMaze and AntMaze variants, Adroit and the `mujoco/*` locomotion sets,
but not Kitchen. Copy a config, then set `task` (any new name), `dataset` and `horizon`
(the dataset's evaluation episode length, which the manifest also records). Set
`reward_scale` if rewards are large, then prepare the data and run with `TASK=<name>`.
Success is the environment's own `success`/`is_success` flag. Environments without one
(locomotion) never count as successes, so judge them by return or normalized score.
Long-episode tasks such as AntMaze (700-1000 steps) need a larger `online_steps`
than 20000.

## Troubleshooting

- **`CUDA unavailable`**: the installed torch has no CUDA support for this GPU, or there
  is no GPU. Install a matching build or use `DEVICE=cpu`.
- **`Prepared dataset hash mismatch`**: the `.npz` changed after its manifest was
  written. Re-run `flowq.light_data` for that task or re-copy `data/light/`.
- **PointMaze cannot find the dataset**: `data/light/minari/` is missing. The
  environment is rebuilt from the Minari dataset, so it is needed at run time, not only
  for data preparation.
- **`ImportError: libGL.so.1`** (on headless Linux, from opencv): install the system
  OpenGL library (e.g. `libgl1`) or replace `opencv-python` with `opencv-python-headless`.
- **Results differ from another machine**: expected at the roundoff level and beyond
  (different GPUs, torch versions and physics roundoff). Compare methods within one
  machine's runs.
