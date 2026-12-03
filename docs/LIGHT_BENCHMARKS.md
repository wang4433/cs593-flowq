# Lightweight state benchmarks

To set up and run this on another machine (GPU, CPU or SLURM), see [LIGHT_RL.md](LIGHT_RL.md).

The same runner also covers PointMaze Medium and Adroit pen/door (human demonstrations)
through any Minari D4RL dataset; tasks, settings and how to add datasets are in LIGHT_RL.md.

`flowq.light_rl` adds continuous-action Flow BC, DSRL and dual RL for PushT and
PointMaze U-Maze. It reuses `DSRLLearner.update` and `DualLearner.update_flow` without
changing the Robomimic implementations. All results are new pilot experiments;
no performance improvement is assumed.

## Environment and data contracts

- **PushT:** `gym_pusht/PushT-v0`, state observations, no rendering, 300-step limit.
  Official Diffusion Policy demonstrations:
  https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip .
  `[agent_x, agent_y, block_x, block_y, angle]` becomes the first four coordinates
  plus sine/cosine of the angle, identically for demonstrations and live observations.
  Native target-position actions `[0,512]^2` are mapped to `[-1,1]^2`. Four-step
  chunks execute open loop, stopping early on termination. Demonstration endpoints
  use last-action padding; chunks never cross episodes. Native coverage reward and
  success termination are retained.
- **PointMaze:** Minari `D4RL/pointmaze/umaze-v2`; the environment is recovered with
  `recover_environment(eval_env=True)`. Observations concatenate the four physical
  state values with the two desired-goal values. Actions are native `[-1,1]^2`,
  with chunk length one. The dataset's evaluation maze, fixed-goal convention,
  sparse reward, continuing-task behavior and 300-step limit are retained.
  BC uses the original demonstration goals, not relabeled goals.
- For both tasks the learner additionally observes time remaining. The runner
  explicitly optimizes a finite 300-step horizon: both termination and timeout
  stop bootstrap. PointMaze does not terminate at first success. Evaluation reports
  undiscounted native return and whether success occurred anywhere in the episode.
  This success metric is not a D4RL normalized score.

Whole demonstration episodes are shuffled with split seed 123; 10% are reserved
before chunking. To bound setup/training cost, PointMaze uses approximately 200k
training transitions and 20k validation transitions, retaining whole episodes.
PushT uses all 206 demonstrations split into 186 train and 20 validation episodes.
Normalization is fitted only on the training split. Data manifests record selected
IDs and source/prepared-data SHA256 hashes. No evaluation trajectories enter BC.

## Setup and commands

The isolated `.venv-light` inherits CUDA torch from `.conda/envs/cs593-gpu`, while
installing new environment dependencies locally. Existing robotics environments
are not modified. `requirements.light.txt` pins direct dependencies;
`requirements.light.lock.txt` records the installed full environment (CUDA torch
may require the corresponding PyTorch wheel index when recreating it).

```bash
.conda/envs/cs593-gpu/bin/python -m venv --system-site-packages .venv-light
.venv-light/bin/python -m pip install -r requirements.light.txt
.venv-light/bin/python -m flowq.light_data --task pusht --chunk 4
.venv-light/bin/python -m flowq.light_data --task pointmaze --chunk 1
sbatch scripts/test_light.sh
# Set TEST_JOB to the smoke-test job ID; training starts only after it passes.
sbatch --dependency=afterok:$TEST_JOB --export=ALL,TASK=pusht scripts/submit_light.sh
sbatch --dependency=afterok:$TEST_JOB --export=ALL,TASK=pointmaze scripts/submit_light.sh
```

All job scripts request A100 (`a100-40gb`). Each task job trains one BC checkpoint
(10k updates), then three seeds each of DSRL and dual, concurrently on its GPU.
Each RL run uses 20 BC warmup episodes, 1k critic-only and 1k joint pretraining
updates, then 20k online environment steps at one update per chunk decision.
Final evaluation uses 50 held-out seeds (60000–60049), paired across BC,
correction-only (dual runs), and steered policies. These are bounded pilots, not
claims that 20k steps or one BC seed suffice for strong benchmark performance.

The two methods share the same BC file and matching initial actors/critics. Warmup
replay hashes must agree within each training seed. Each run records its source
hashes, dependency versions, data identity, checkpoints and individual evaluation
episodes. The job requires matching warmup hashes and BC-arm evaluation starts, and reports
(rather than requires) bit-identical BC-arm results: PushT's physics can differ at
roundoff level between processes. The agreement is in `comparison.json`. It exits nonzero if any child run fails. Old Robomimic run directories
are never reused.

`tests_light/test_light.py` checks coordinates, chunk discounting, terminal bootstrap,
matched initialization, data splits, deterministic real resets and steps, short
real BC/RL training, frozen-base identity, and checkpoint evaluation round trips.
The A100 smoke job additionally performs CUDA updates for both methods and tasks.
Smoke-test success is implementation evidence, not evidence of improved return.
