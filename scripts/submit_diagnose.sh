#!/bin/bash
# Square failure diagnosis on the 200 held-out starts (seeds 60000+), using the final learners of a
# chunk RL job (default: 12579880). Evaluation only, no training.
# 1) videos (default: three policies on start 60034, training seed 0; VIDEOS/VIDEO_ONLY below);
# 2) per-step replays of BC + DSRL/dual seeds 0-4, gripper sampled (as trained) and most-likely;
# 3) summary: reproduction check against heldout.json, failure categories, paired gripper comparison.
#SBATCH -A rpaleja
#SBATCH -p a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --job-name=diagnose
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
ROOT=/scratch/gilbreth/hmoondra/cs593_project/cs593-flowq
cd "$ROOT"
export PY="$ROOT/.conda/envs/cs593/bin/python" FLOW=runs/chunk_bc/h4_wide/flow_50000.pt
export PYTHONPATH="$ROOT" NUMBA_CACHE_DIR="$ROOT/.cache/numba" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1
export SRC=${SRC:-runs/chunk_rl_12579880} OUT=runs/diagnose_$SLURM_JOB_ID
VIDEO_SEED=${VIDEO_SEED:-60034} P=${SLURM_CPUS_PER_TASK:-8}
# Videos: one "run_dir arm name label held-out_seed" line each (label underscores become spaces).
# Default: the three policies on VIDEO_SEED. VIDEO_ONLY=1 stops after the videos. Example (nut jams):
#   VIDEO_ONLY=1 VIDEOS="dsrl_s0 bc bc BC_(frozen_flow) 60188
#   dsrl_s0 dsrl dsrl DSRL_(training_seed_0) 60190
#   dual_s0 dsrl dual Dual_RL_(training_seed_0) 60009" sbatch scripts/submit_diagnose.sh
VIDEOS=${VIDEOS:-"dsrl_s0 bc bc BC_(frozen_flow) $VIDEO_SEED
dsrl_s0 dsrl dsrl DSRL_(training_seed_0) $VIDEO_SEED
dual_s0 dsrl dual Dual_RL_(training_seed_0) $VIDEO_SEED"}
VIDEO_ONLY=${VIDEO_ONLY:-0}
mkdir -p "$OUT/videos"
stamp () { echo "== $(date '+%F %T') $*"; }

stamp "videos (EGL rendering on the GPU)"
echo "$VIDEOS" | grep . | xargs -P 3 -L 1 bash -c '
  $PY scripts/diagnose_failures.py video --checkpoint $SRC/$0/chunk_rl.pt --flow $FLOW --arm $1 \
    --episode-seed $4 --label "${3//_/ }" --out $OUT/videos/seed$4_$2 \
    > $OUT/videos/seed$4_$2.log 2>&1 || echo "video failed: seed$4_$2"; tail -1 $OUT/videos/seed$4_$2.log'
[ "$VIDEO_ONLY" = 1 ] && { stamp "done (videos only): $OUT/videos"; exit 0; }

stamp "per-step replays: BC + DSRL/dual seeds 0-4, gripper sampled and most-likely"
runs=$(for g in sample argmax; do echo "dsrl_s0 bc $g bc"; for m in dsrl dual; do for s in 0 1 2 3 4; do
  echo "${m}_s$s dsrl $g ${m}_s$s"; done; done; done)
echo "$runs" | CUDA_VISIBLE_DEVICES="" xargs -P "$P" -L 1 bash -c '
  $PY scripts/diagnose_failures.py run --checkpoint $SRC/$0/chunk_rl.pt --flow $FLOW --arm $1 --gripper $2 \
    --episodes 200 --seed 60000 --out $OUT/$3_$2 > $OUT/$3_$2.log 2>&1 || echo "failed: $3_$2"; tail -1 $OUT/$3_$2.log'

stamp "summary"
$PY scripts/diagnose_failures.py summarize --dir "$OUT" --reference "$SRC"
stamp "done: $OUT"
