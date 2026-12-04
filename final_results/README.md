# Steering and Reshaping Frozen Flow-Matching Policies with Reinforcement Learning

This report describes the methods we compare (behaviour cloning with a flow-matching policy, DSRL noise steering,
and our Dual RL method), the theory behind each, and the results of every run on robomimic (state and image
observations), PushT, and D4RL tasks. Side-by-side behaviour videos and filmstrips are described in Section 9.

## 1. Overview

A behaviour-cloning (BC) policy trained by flow matching turns random noise into an action. We keep that
policy **frozen** and improve it with reinforcement learning in two complementary ways:

1. **Noise steering (DSRL).** Learn *which noise* to feed the frozen flow. The flow is untouched, so every
   action stays something the BC policy can produce.
2. **Flow reshaping.** Learn a small, bounded *correction to the flow's velocity field*, so the same noise
   produces a slightly better action.

**Dual RL** does both at once and shares one critic between them. Its correction is trained on the actions the
steering policy actually leads to (Section 5.3), so steering and reshaping improve the same executed policy.
Appendix A reports an earlier version of Dual RL, whose correction was trained on random noise, and a gated
variant tested on the light tasks.

Main findings (details in Section 8):

- RL on top of a frozen flow BC policy improves it wherever the BC policy already succeeds some of the time:
  robomimic state tasks (DSRL +6 to +12 points over BC, Dual +4 to +13), image Lift (+9 to +10), image Can (Dual
  +4.5 at β = 0.1) and PointMaze (medium: normalized score 2 → 66 with DSRL, 78 with Dual). Where BC never or rarely
  succeeds (Adroit door, PushT, image Square), no method helps.
- Dual RL's most consistent effect is **faster task completion**: on average 6 to 13 steps faster than DSRL on
  every robomimic state task (faster in every training seed) and 5 to 22 steps faster on the image tasks.
- On success rate, Dual is not significantly worse than DSRL in any setting reported here, and it is better on
  image Can (p = 0.035), PointMaze medium (p = 0.002) and robomimic Lift (p = 0.07).
- On image observations the noise steering needs a much weaker KL restraint (β = 0.1) than the β = 3 used on
  state observations, because the image BC policy's actions change little with its noise.

## 2. Base policy: flow-matching behaviour cloning

### 2.1 Flow matching

A flow-matching policy defines a velocity field $v_\phi(t, x, s)$ over an action (or action chunk) $x$, conditioned
on the observation $s$, for $t \in [0, 1]$. It is trained by conditional flow matching on demonstration pairs
$(s, a)$:

$$
x_0 \sim \mathcal N(0, I),\qquad x_t = (1-t)\,x_0 + t\,a,\qquad
\mathcal L(\phi) = \mathbb E_{(s,a),\,x_0,\,t}\,\big\| v_\phi(t, x_t, s) - (a - x_0) \big\|^2 .
$$

To act, the policy draws noise $z \sim \mathcal N(0, I)$ and integrates the ODE $\dot x = v_\phi(t, x, s)$ from
$x(0) = z$ to $t = 1$:

$$ a = f_{\mathrm{BC}}(s, z) = \mathrm{ODE}_{v_\phi}(s, z). $$

For a fixed observation, $f_{\mathrm{BC}}$ is a deterministic map from noise to action; the policy is stochastic
only through $z$. This is what makes steering possible: choosing $z$ chooses among the actions the BC policy
already knows.

### 2.2 The BC policies used here

| Domain | BC policy | Action output | Decoding |
|---|---|---|---|
| Robomimic state: Can, Lift | single-step flow (2 × 128 MLP), 10k updates, used as a chunk of 1 | 6-D arm command (tanh-squashed) + 3-way gripper head | RK4, 16 steps |
| Robomimic state: Square | chunked flow (4 × 512, EMA), chunk of 4 steps | 4 × (6-D arm + gripper) | RK4, 16 steps |
| Robomimic image: Can, Square | ReinFlow's released 1-Rectified-Flow policies: ViT on a 96 × 96 camera (Can: wrist, Square: front) + 9 proprio values, 3 × 512 MLP | chunk of 4 × 7-D actions | Euler, 8 steps, clipped to [−1, 1] each step |
| Robomimic image: Lift | same architecture, trained by us with ReinFlow's own Lift recipe (100 demonstrations, 2000 epochs, wrist camera) | chunk of 4 × 7-D | Euler, 8 steps |
| PushT, PointMaze, Adroit | continuous flow, 3 × 256 MLP, 10k updates | 2-D (PushT, chunk 4; PointMaze, chunk 1), 24-D (pen), 28-D (door) | 8 steps |

In robomimic state tasks the gripper is a separate categorical head of the frozen BC policy; its command is
sampled per step and is not steered. The image policies treat the gripper as the seventh continuous action.
We use 8 decoding steps for the image policies, rather than ReinFlow's 1, because with a single step the action
barely depends on the noise and there would be nothing to steer.

## 3. RL problem

The robot acts in chunks: one decision produces $H$ actions that are executed open loop (H = 1 for Can and
Lift state, 4 for Square state and all image policies, 4 for PushT, 1 for PointMaze and Adroit). The learners
observe the BC policy's normalized observation plus the fraction of the episode remaining (image tasks: the BC
policy's 137-D visual-proprioceptive embedding plus time remaining). A transition is one chunk, with reward and
discount accumulated over the $n \le H$ executed steps:

$$
y = \sum_{k<n} \gamma^k r_k \;+\; \gamma^n (1 - \mathrm{done})\, \min_{i} \bar Q_i(s', a'), \qquad a' = \text{next action of the current policy}.
$$

| Domain | Reward | Discount | Episode length |
|---|---|---|---|
| Robomimic (state and image) | +40 on success, 0 otherwise; episode ends at success | 0.997 | 300 (Can, Lift), 500 (Square state), 400 (Square image) |
| PushT | the task's coverage reward | 0.99 | 300 |
| PointMaze | 1 per step at the goal (episode continues) | 0.99 | 300 (U-Maze), 600 (medium) |
| Adroit pen, door | dense task reward, scaled by 0.0227 (pen) or 0.068 (door) for learning only | 0.99 | 200 |

The success-only reward makes the value of an episode depend mainly on whether it succeeds; speed still matters
weakly through discounting.

## 4. Noise steering: DSRL

DSRL learns a policy over the noise, $\pi_\omega(z \mid s)$, and executes $a = f(s, z)$ with the frozen flow $f$.
We use the **noise-aliasing** variant (DSRL-NA), which has three networks:

- **Action critic** $Q_A(s, a)$ (twin critics): trained by TD on the actions actually executed (target in Section 3).
- **Noise critic** $Q_W(s, z)$ (twin critics): distilled from the action critic through the frozen decoder,
  $$ Q_W(s, z) \approx \min_i Q_{A,i}\big(s, f(s, z)\big), $$
  on noise drawn half from the prior $\mathcal N(0, I)$ and half from the current noise policy. Many noises map to
  similar actions ("aliasing"), so learning $Q_W$ this way is far more sample-efficient than learning it from
  the environment directly.
- **Noise policy** $\pi_\omega(z \mid s) = \mathcal N(\mu_\omega(s), \sigma_\omega(s)^2)$, with mean bounded by
  $2\tanh(\cdot)$ and standard deviation in [0.2, 1], trained to maximize the noise critic under a KL restraint
  toward the prior noise:
  $$ \max_\omega\; \mathbb E_{z \sim \pi_\omega(\cdot\mid s)}\Big[\min_i Q_{W,i}(s, z)\Big] - \beta\, \mathrm{KL}\big(\pi_\omega(\cdot\mid s)\,\|\,\mathcal N(0, I)\big). $$

**The KL weight β controls how far steering may move the noise away from what the BC policy was trained with.**
Values used: β = 3 on robomimic state, β = 3 and β = 0.1 on robomimic image (each table row names its β), and
β = 0.03 on PushT and D4RL. For the robomimic state gripper, critic values average over 8 sampled gripper sequences from the frozen
gripper head.

## 5. Dual RL: steering plus flow reshaping

### 5.1 Residual flow

Dual RL adds a bounded, zero-initialized correction to the BC velocity field:

$$ v(t, x, s) = v_{\mathrm{BC}}(t, x, s) + r\,\tanh\!\big(g_\theta(s, x, t)\big), \qquad r = 0.5, $$

so at the start of training the corrected flow equals the BC flow exactly. The noise policy, the noise critic
and the TD targets all use the **corrected** flow $f_\theta$, so steering and reshaping act on the same executed
policy and share the action critic.

### 5.2 Training the correction: critic-weighted flow matching

Every 5 critic updates, for $S$ replay states (64 on robomimic, 32 on light tasks) we draw $M = 32$ candidate
noises per state **from the steering policy**, $z_j \sim \pi_\omega(\cdot \mid s)$, decode them through the
**frozen BC flow** to candidate actions $a_j = f_{\mathrm{BC}}(s, z_j)$, and weight them by the action critic
within each state:

$$ w_j \propto \exp\!\big(Q_A(s, a_j)/\tau_s\big), \qquad \sum_j w_j = 1. $$

The correction is then trained by weighted flow matching toward those candidates:

$$ \mathcal L(\theta) = \sum_j w_j\, \mathbb E_{x_0, t}\,\big\| v(t, x_t^{(j)}, s) - (a_j - x_0) \big\|^2,
\qquad x_0 \sim \mathcal N(0, I),\quad x_t^{(j)} = (1-t)\,x_0 + t\,a_j . $$

Its target distribution is the steered BC policy tilted toward high value,
$\pi_{\mathrm{steer}}(a\mid s)\,\exp(Q_A(s,a)/\tau)$, where $\pi_{\mathrm{steer}}$ is the distribution of
$f_{\mathrm{BC}}(s, z)$ with $z \sim \pi_\omega(\cdot\mid s)$. Candidates always come from the frozen BC flow, so
repeated updates do not compound on each other.

**Per-state weight cap.** A noisy critic can make the weights collapse onto one lucky candidate. Each state's
temperature $\tau_s$ is chosen by bisection as the sharpest one that keeps the weights within a KL budget of
uniform,
$$ \mathrm{KL}(w \,\|\, \mathrm{uniform}) = \log M - H(w) \le c, \qquad c = 1 \text{ nat}, $$
with $c$ ramped from 0 over the first 4000 correction updates (1000 on light tasks). The cap limits the
candidate weighting, not the fitted policy directly.

### 5.3 Why the candidates come from the steering policy

The correction reshapes the flow that steering feeds its noise into. If it were trained on random-noise
candidates, it would improve actions for noise that steering does not use, while still changing what the steered
noise decodes to, so the two learners would partly undo each other. Drawing the candidates from
$\pi_\omega$ makes the correction improve the region of action space the executed policy actually visits. An
earlier version of Dual RL used random-noise candidates; its results and a direct comparison with Dual are in
Appendix A.1.

### 5.4 Hyperparameters

| | Robomimic state | Robomimic image | PushT / D4RL |
|---|---|---|---|
| Critics, noise policy, correction | 3 × 256 MLPs with LayerNorm | 3 × 256 MLPs with LayerNorm | 2 × 128 MLPs with LayerNorm |
| Batch, learning rate, target update τ | 256, 3e-4, 0.005 | 256, 3e-4, 0.005 | 128, 3e-4, 0.005 |
| Updates per decision | 5 | 5 | 1 |
| BC warmup episodes; critic-only + joint pre-training updates | 50; 2000 + 2000 | 50; 2000 + 2000 | 20; 1000 + 1000 |
| Online environment steps | 20k (Can, Lift), 40k (Square) | 20k (Can, Lift), 40k (Square) | 20k |
| KL weight β | 3 | 3 or 0.1 | 0.03 |
| Correction: bound r, update every, candidates × states, weight cap (ramp) | 0.5, 5, 32 × 64, 1 nat (4000) | 0.5, 5, 32 × 64, 1 nat (4000) | 0.5, 5, 32 × 32, 1 nat (1000) |
| Training seeds | 3 | 3 | 3 |

## 6. Evaluation protocol

Each trained run is evaluated on held-out starts (robomimic: 200 starts, seeds 60000 to 60199; light tasks: 50
starts) with fixed per-episode noise seeds. In every evaluation the frozen BC policy is re-evaluated on the
same starts and noise, so every comparison is **paired**: the same start for every method. We report success
rate pooled over 3 training seeds (600 robomimic episodes or 150 light-task episodes per method), steps per
successful episode, and paired comparisons: the number of starts only one method solves, with a two-sided
sign test, and the mean step difference on starts both solve (light tasks: the mean return difference, since
their episodes run to the time limit).

## 7. Results

"Dual, correction only" is Dual's corrected flow run with random noise and no steering. Bold marks the best of
BC, DSRL and Dual in each row. Full numbers, including per-seed successes and the source run of every value, are in
`tables/results.csv` and `tables/paired_comparisons.csv`; `tables/results_tables.md` has every table and paired
comparison (regenerate from the repo root with `python3 final_results/scripts/build_results.py`).

### 7.1 Robomimic, state observations (success rate, 600 episodes per method)

| Task (KL weight) | BC | DSRL | Dual | Dual, correction only |
|---|---|---|---|---|
| Can (β = 3) | 0.610 | **0.725** | 0.707 | 0.720 |
| Lift (β = 3) | 0.495 | 0.577 | **0.622** | 0.593 |
| Square (β = 3) | 0.735 | **0.797** | 0.777 | 0.750 |

### 7.2 Robomimic, image observations (success rate, 600 episodes per method)

| Task (KL weight) | BC | DSRL | Dual | Dual, correction only |
|---|---|---|---|---|
| Can (β = 3) | 0.745 | 0.743 | 0.752 | 0.768 |
| Can (β = 0.1) | 0.740 | 0.750 | **0.785** | 0.792 |
| Square (β = 3) | 0.360 | 0.353 | 0.355 | 0.340 |
| Square (β = 0.1) | 0.400 | 0.360 | 0.390 | 0.350 |
| Lift (β = 0.1) | 0.867 | 0.960 | **0.970** | 0.962 |

Each row is one job, so its BC value is that job's own re-evaluation of the same BC policy (image Square's BC
gives 0.36 on A30 and 0.40 on A100 GPUs; compare within a row).

### 7.3 PushT and D4RL (150 episodes per method; β = 0.03)

PushT and PointMaze U-Maze report mean return (no PushT run reaches the 95 % coverage that counts as success;
every PointMaze U-Maze run always reaches the goal, and the return counts steps spent at the goal). The others
report D4RL normalized score, with success rate in parentheses.

| Task | BC | DSRL | Dual | Dual, correction only |
|---|---|---|---|---|
| PushT (return) | **35.9** | 31.8 | 30.5 | 30.7 |
| PointMaze U-Maze (return) | 105.3 | 161.8 | **178.8** | 115.9 |
| PointMaze medium | 2.0 (0.600) | 65.6 (0.567) | **77.6 (0.700)** | 8.1 (0.827) |
| Adroit pen | 36.1 (0.580) | 38.8 (0.640) | **43.2** (0.593) | 40.5 (0.740) |
| Adroit door | 0.2 (0.000) | 0.1 (0.000) | 0.2 (0.000) | 0.2 (0.000) |

### 7.4 Speed: steps per successful episode (robomimic)

| Task | BC | DSRL | Dual |
|---|---|---|---|
| Can, state (β = 3) | 119 | 117 | **111** |
| Lift, state (β = 3) | 57 | 51 | **44** |
| Square, state (β = 3) | 168 | 155 | **142** |
| Can, image (β = 3) | 164 | 165 | **157** |
| Can, image (β = 0.1) | 164 | 156 | **152** |
| Square, image (β = 3) | 225 | 229 | **208** |
| Square, image (β = 0.1) | 234 | 218 | **211** |
| Lift, image (β = 0.1) | 65 | 44 | **40** |

### 7.5 Paired comparisons on the same held-out starts

| Domain | Task | Comparison | Starts only first solves / only second solves | p (sign test) | Difference on starts both solve (first − second) |
|---|---|---|---|---|---|
| Robomimic state | Can (β = 3) | Dual vs DSRL | 70 / 81 | 0.416 | −6.1 ± 0.7 steps |
| Robomimic state | Lift (β = 3) | Dual vs DSRL | 118 / 91 | 0.072 | −6.3 ± 1.1 steps |
| Robomimic state | Square (β = 3) | Dual vs DSRL | 59 / 71 | 0.335 | −12.7 ± 2.6 steps |
| Robomimic state | Can (β = 3) | DSRL vs BC | 89 / 20 | < 0.001 | −1.6 ± 0.6 steps |
| Robomimic state | Lift (β = 3) | DSRL vs BC | 71 / 22 | < 0.001 | −3.7 ± 1.3 steps |
| Robomimic state | Square (β = 3) | DSRL vs BC | 72 / 35 | < 0.001 | −12.9 ± 3.2 steps |
| Robomimic state | Can (β = 3) | Dual vs BC | 124 / 66 | < 0.001 | −6.9 ± 0.8 steps |
| Robomimic state | Lift (β = 3) | Dual vs BC | 143 / 67 | < 0.001 | −12.7 ± 2.5 steps |
| Robomimic state | Square (β = 3) | Dual vs BC | 89 / 64 | 0.052 | −23.2 ± 3.5 steps |
| Robomimic image | Can (β = 0.1) | Dual vs DSRL | 56 / 35 | 0.035 | −7.0 ± 1.4 steps |
| Robomimic image | Can (β = 0.1) | Dual vs BC | 69 / 42 | 0.013 | −16.8 ± 1.7 steps |
| Robomimic image | Can (β = 3) | Dual vs DSRL | 42 / 37 | 0.653 | −11.9 ± 1.7 steps |
| Robomimic image | Square (β = 0.1) | Dual vs DSRL | 68 / 50 | 0.117 | −7.4 ± 4.5 steps |
| Robomimic image | Square (β = 0.1) | DSRL vs BC | 46 / 70 | 0.032 | −21.8 ± 4.5 steps |
| Robomimic image | Square (β = 3) | Dual vs DSRL | 58 / 57 | 1.000 | −21.9 ± 4.3 steps |
| Robomimic image | Lift (β = 0.1) | Dual vs DSRL | 15 / 9 | 0.307 | −4.9 ± 0.5 steps |
| Robomimic image | Lift (β = 0.1) | Dual vs BC | 79 / 17 | < 0.001 | −26.9 ± 1.3 steps |
| Light | PointMaze medium | Dual vs DSRL | 30 / 10 | 0.002 | return +41.2 ± 15.4 (all episodes) |
| Light | PointMaze U-Maze | Dual vs DSRL | (all succeed) | | return +17.1 ± 1.3 (all episodes) |
| Light | Adroit pen | Dual vs DSRL | 14 / 21 | 0.311 | return +381 ± 431 (all episodes) |

`tables/results_tables.md` also compares Dual's correction alone with full Dual in every setting.

## 8. Discussion

**RL on a frozen flow policy works where the BC policy has something to work with.** On robomimic state tasks
both RL methods beat BC (DSRL by 6 to 12 points, Dual by 4 to 13); on image Lift both add about 10 points; on
PointMaze they turn a BC policy that reaches the goal late into one that reaches it quickly (PointMaze medium
normalized score: BC 2, DSRL 66, Dual 78). Where BC never succeeds (Adroit door, PushT), neither steering nor
reshaping can find success, and on image Square, whose BC policy succeeds only about 36 to 40 % of the time, no
method improved it.

**Dual RL's consistent benefit is speed.** On all three robomimic state tasks Dual finishes on average 6 to 13
steps sooner than DSRL on starts both solve, and it is faster in every training seed (2 to 15 steps per seed); on
images it is 5 to 22 steps faster. The correction alone is within 6 steps of the full method on the state tasks,
so the speed-up comes from reshaping the action distribution rather than from choosing noise.

**On success rate, Dual matches or beats DSRL.** Dual is significantly better than DSRL on image Can at β = 0.1
(56 vs 35 starts, p = 0.035) and on PointMaze medium (30 vs 10, p = 0.002), and better on robomimic Lift (118 vs
91, p = 0.07). In the other settings reported here the two tie.

**Images need a weaker KL restraint.** The image BC policy's actions change little with its noise (about 0.03 on a
−1 to 1 scale). With β = 3 the noise policy stayed at the prior: steered actions differed from BC's by about
0.0001, and DSRL performed exactly like BC. With β = 0.1 the noise moves and Dual improves image Can by about 4
points over BC on the same starts (69 vs 42 starts, p = 0.013) while finishing 17 steps sooner.

**Failure modes (image Can, β = 3).** About half of the remaining failures are grasp failures (the can is never
lifted), and no method fixes them; the corrected flow's speed-up comes from grasping earlier (the can is first
lifted 7 to 9 steps sooner than with BC).

## 9. Behaviour media

The videos illustrate Dual's speed. `final_results/scripts/render_media.sh` replays the seed-0 policy of BC, DSRL
and Dual on the same held-out starts, chosen from the held-out records as follows: every method solved the start,
and Dual finished sooner than both others. Starts are ranked by how many steps sooner Dual finished than the faster
of BC and DSRL. On the light tasks every episode runs to the time limit, so starts are ranked by how much higher
Dual's return was; on PointMaze a higher return means reaching the goal sooner. Each video is a fresh replay with
the evaluation's own noise seed, and a start is used only if, in the replay itself, every method succeeds and Dual
finishes first; each task shows the first three such starts in the ranking, and labels give the replay's own
numbers. 65 of the 81 replays shown reproduce the held-out episode exactly; the other 16 (state Square, image Can,
image Lift) differ from it in step count.
These are selected best cases for Dual, not typical episodes: the averages are in Section 7.4. PushT and Adroit
door have no media, because no method succeeds on them.

Robomimic state shows the β = 3 runs, image tasks the β = 0.1 runs. Files:

- `media/videos/<domain>_<task>/start<seed>_<method>.mp4`: one video per method and start;
- `media/videos/<domain>_<task>/start<seed>_side_by_side.mp4`: all methods side by side (a finished episode holds
  its last frame);
- `media/images/<domain>_<task>/start<seed>_filmstrip.png`: six frames per method across the episode.

Every panel is labelled with the method, its steps (light tasks: return) and the start. `media/` is not in git;
regenerate it with the script.

## 10. Reproduction

All commands run from the repository root. The Slurm scripts carry this cluster's account and partitions
(`#SBATCH -A rpaleja`); elsewhere override them on the command line (`sbatch -A <account> -p <partition> ...`).
`runs/`, `models/` and `data/` are not in git (too large): BC checkpoints, datasets and RL runs must be copied over
or regenerated with the commands below. Each run directory keeps its full `config.json`, so every number in
`tables/results.csv` can be traced to the exact settings that produced it.

**Code.** `flowq/dsrl.py` (noise steering), `flowq/dual.py` (Dual RL), `flowq/chunk_rl.py` (robomimic state),
`flowq/img_rl.py` (robomimic image), `flowq/light_rl.py` (PushT and D4RL). Configs: `configs/`. **Naming in code
and configs:** Dual RL is the method `dual_aware` (config `dual.candidates: actor`; config files
`*_dual_aware*` and `*_dual_awaresucc*`); the earlier version of Appendix A is the method `dual`
(`candidates: prior`; config files `*_dual_klcapsucc*`, and the light-task method `dual`).

**Environments.** robomimic state: `.conda/envs/cs593-gpu`; robomimic image: `.conda/envs/cs593-img` (the scripts
add `shims/` to `PYTHONPATH`, a `mujoco_py` stand-in for robomimic 0.3.0's import); PushT and D4RL: `.venv-light`
(setup in `docs/LIGHT_RL.md`).

### 10.1 Frozen BC policies

| Domain | Checkpoint | How it was made |
|---|---|---|
| State Can, Lift | `runs/chunk_bc/{can,lift}_stage1_h1/flow.pt` | stage-1 BC (`python -m flowq.runner train-bc --config configs/<task>_bc_stage1.json --out ...`, see `docs/REPORT.md`), re-saved as a chunk of 1 with `scripts/convert_stage1_flow.py` |
| State Square | `runs/chunk_bc/h4_wide/flow_50000.pt` | `python -m flowq.chunk train --config configs/square_bc_deep.json --chunk 4 ...`; the network-size overrides and training options are stored in the checkpoint (`config`, `options`) |
| Image Can, Square | `models/reinflow/{can,square}/state_2000.pt` + `normalization.npz` | ReinFlow's released checkpoints (Hugging Face dataset `ReinFlow/ReinFlow-data-checkpoints-logs`) |
| Image Lift | `models/reinflow/lift/state_2000.pt` + `normalization.npz` | trained by us with ReinFlow's recipe (`cfg/robomimic/pretrain/lift/pre_reflow_mlp_img.yaml`): `TASK=lift sbatch scripts/submit_reinflow_bc.sh` (needs ReinFlow's `lift-img` data in `data/reinflow/robomimic/lift-img/`) |
| PushT, D4RL | `runs/light_<task>_<job>/bc/flow.pt` | trained by `scripts/submit_light.sh` in the same job |

The image configs point at a ReinFlow checkout through `image.reinflow_root` (an absolute path on this cluster);
change it to your clone of ReinFlow before running.

### 10.2 RL runs behind each table

Every job trains its methods for seeds 0, 1, 2, evaluates them (and BC) on the same held-out starts and noise, and
writes `comparison.json`. Output: `runs/<script>_<job id>[_task]/`.

| Table rows | Command | Source job |
|---|---|---|
| State Can β = 3: BC, DSRL (and the earlier dual, Appendix A) | `TASK=can FLOW=runs/chunk_bc/can_stage1_h1/flow.pt DSRL_TAG=succ20k DUAL_TAG=klcapsucc20k sbatch scripts/submit_chunk_rl.sh` | `chunk_rl_12711426` |
| State Lift β = 3: BC, DSRL (and the earlier dual) | `TASK=lift FLOW=runs/chunk_bc/lift_stage1_h1/flow.pt DSRL_TAG=succ20k DUAL_TAG=klcapsucc20k sbatch scripts/submit_chunk_rl.sh` | `chunk_rl_12764882` |
| State Square β = 3: BC, DSRL (and the earlier dual) | `TASK=square FLOW=runs/chunk_bc/h4_wide/flow_50000.pt DSRL_TAG=succ40k DUAL_TAG=klcapsucc40k sbatch scripts/submit_chunk_rl.sh` | `chunk_rl_12726860` |
| State Can β = 3: Dual | `TASK=can FLOW=runs/chunk_bc/can_stage1_h1/flow.pt DSRL_TAG=succ20kmc DUAL_TAG=awaresucc20k DSRL_SEEDS="" REUSE_DSRL=runs/chunk_rl_12711426 REUSE_DSRL_SEEDS="0 1 2" sbatch scripts/submit_chunk_rl.sh` | `chunk_rl_12829103` |
| State Lift β = 3: Dual | as above with `TASK=lift`, the Lift flow, `REUSE_DSRL=runs/chunk_rl_12764882` | `chunk_rl_12829104` |
| State Square β = 3: Dual | `TASK=square`, the Square flow, `DSRL_TAG=succ40kmc DUAL_TAG=awaresucc40k REUSE_DSRL=runs/chunk_rl_12726860` | `chunk_rl_12829105` |
| Image Can, β = 3 | `TASK=can METHODS="dsrl dual_aware" sbatch scripts/submit_img_rl.sh` | `img_rl_12803904_can` |
| Image Can, β = 0.1 | `TASK=can METHODS="dsrl_kl01 dual_aware_kl01" sbatch scripts/submit_img_rl.sh` | `img_rl_12813854_can` |
| Image Square, β = 3 | `TASK=square METHODS="dsrl dual_aware" sbatch scripts/submit_img_rl.sh` (our job reused the DSRL runs of `img_rl_12793598_square` via `REUSE_DSRL`) | `img_rl_12803905_square` |
| Image Square, β = 0.1 | `TASK=square METHODS="dsrl_kl01 dual_aware_kl01" sbatch scripts/submit_img_rl.sh` | `img_rl_12829315_square` |
| Image Lift, β = 0.1 | `TASK=lift METHODS="dsrl_kl01 dual_aware_kl01" sbatch scripts/submit_img_rl.sh` | `img_rl_12829207_lift` |
| Light: BC, DSRL (and the earlier dual) | `sbatch --export=ALL,TASK=<task> scripts/submit_light.sh` | `light_<task>_<base job>` |
| Light: Dual | `METHODS=dual_aware FLOW=runs/light_<task>_<base job>/bc/flow.pt BASELINE_RUN=runs/light_<task>_<base job> TASK=<task> sbatch scripts/submit_light.sh` | `light_<task>_<Dual job>` |
| Light: Gated (Appendix A) | as Dual with `METHODS=gated` | `light_<task>_<gated job>` |

`<task>` is one of `pusht`, `pointmaze`, `pointmaze_medium`, `pen_human`, `door_human`; the job ids per task are
in `LIGHT_JOBS` in `final_results/scripts/build_results.py`. The `*mc` DSRL configs differ from the plain ones only
in recording `gripper_expectation: monte_carlo`, the estimator the reused DSRL runs were trained with, so the reuse
check accepts them. The image `*_kl01` configs differ from their β = 3 counterparts (Can, Square) only in `kl_beta`.

### 10.3 Tables, media and analysis

* Tables: `python3 final_results/scripts/build_results.py` (reads `runs/`, writes `final_results/tables/`).
* Behaviour media: `sbatch final_results/scripts/render_media.sh` (one GPU; Section 9; rebuilds the tables at the
  end).
* Image action analysis (Section 8): on a GPU node with `MUJOCO_GL=egl`,
  `.conda/envs/cs593-img/bin/python final_results/scripts/img_action_analysis.py runs/img_rl_12803904_can out.json`;
  our output summary is `final_results/analysis/img_can_actions.log` (in that log, `dual_aware` is Dual).

## Appendix A. Other variants

### A.1 Earlier version of Dual RL: correction trained on random noise

Our first version of Dual RL drew the correction's candidate noise from the prior, $z_j \sim \mathcal N(0, I)$,
instead of from the steering policy (everything else as in Section 5). It reshapes the flow that steering feeds its
noise into while optimizing actions for noise steering does not use, so the two learners can partly undo each other.
On robomimic Can, for example, steering added 11.5 points on top of BC (DSRL 0.725 vs BC 0.610) but only 0.5 points
on top of this version's corrected flow (0.765 vs its correction alone, 0.760). Can alone does not separate the two
versions, though: Dual's corrected flow shows the same pattern there (0.707 with steering, 0.720 without, at β = 3).
The direct comparisons below favour Dual on Lift and PointMaze medium and the earlier version on Can. Section 5.2's
steering-policy candidates replaced it.

Robomimic state (β = 3), success rate (steps per success):

| Task | BC | DSRL | Earlier dual | Earlier dual, correction only | Dual |
|---|---|---|---|---|---|
| Can | 0.610 (119) | 0.725 (117) | **0.765** (110) | 0.760 | 0.707 (111) |
| Lift | 0.495 (57) | 0.577 (51) | 0.525 (43) | 0.495 | **0.622** (44) |
| Square | 0.735 (168) | **0.797** (155) | 0.777 (146) | 0.752 | 0.777 (142) |

PushT and D4RL (β = 0.03; return for PushT and U-Maze, otherwise normalized score with success rate):

| Task | BC | DSRL | Earlier dual | Earlier dual, correction only | Dual |
|---|---|---|---|---|---|
| PushT | 35.9 | 31.8 | 28.7 | **41.5** | 30.5 |
| PointMaze U-Maze | 105.3 | 161.8 | **179.6** | 112.2 | 178.8 |
| PointMaze medium | 2.0 (0.600) | 65.6 (0.567) | 62.0 (0.500) | 5.6 (0.667) | **77.6 (0.700)** |
| Adroit pen | 36.1 (0.580) | 38.8 (0.640) | 40.7 (0.653) | 34.1 (0.667) | **43.2** (0.593) |
| Adroit door | 0.2 (0.000) | 0.1 (0.000) | 0.2 (0.000) | 0.2 (0.000) | 0.2 (0.000) |

Paired on the same starts (starts only the first solves / only the second, sign test): Dual vs the earlier
version is clearly better on robomimic Lift (121 / 63, p < 0.001) and PointMaze medium (31 / 1, p < 0.001), ties on
Square (82 / 82) and Adroit pen (9 / 18, p = 0.12), and is worse on robomimic Can (58 / 93, p = 0.005). The earlier
version itself beat DSRL on Can (89 / 65, p = 0.06) but lost to it on Lift (78 / 109, p = 0.03).

### A.2 Gated correction (light tasks only)

Gated keeps DSRL exactly as is (its noise critic only sees the BC flow) and adds an action-space correction
$a' = \mathrm{clip}\big(a + 0.2\tanh(r_\psi(s, a)), -1, 1\big)$ to DSRL's action $a$, executed only if both critics
agree it is better: $\min_i Q_i(s, a') > \max_i Q_i(s, a)$. In practice the gate opened on 0.6 to 11 % of
decisions (25 to 30 % on PushT), so Gated behaved almost exactly like DSRL: PushT 36.7, PointMaze U-Maze 159.3,
PointMaze medium 63.2 (0.560), Adroit pen 39.7 (0.600), Adroit door 0.1; its success rate never differed
significantly from DSRL's.
