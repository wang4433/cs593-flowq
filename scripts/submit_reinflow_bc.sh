#!/bin/bash
#SBATCH -A rpaleja
#SBATCH -p a100-40gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=reinflow_bc
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Pretrain a ReinFlow image ReFlow BC (scripts/train_reinflow_bc.py) and copy its final EMA checkpoint and the
# data's normalization to models/reinflow/$TASK/ for flowq.img_rl (configs/img_$TASK_*.json).
#   TASK=lift sbatch scripts/submit_reinflow_bc.sh       (from the repo root)
set -euo pipefail
ROOT=/scratch/gilbreth/hmoondra/cs593_project/cs593-flowq
cd "$ROOT"
TASK=${TASK:?set TASK, e.g. lift}
PY="$ROOT/.conda/envs/cs593-img/bin/python"
export PYTHONPATH="$ROOT:$ROOT/shims" OMP_NUM_THREADS=4
DATA=data/reinflow/robomimic/$TASK-img
OUT=runs/reinflow_bc/${TASK}_${SLURM_JOB_ID:-local}
$PY -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"
$PY scripts/train_reinflow_bc.py --config cfg/robomimic/pretrain/$TASK/pre_reflow_mlp_img.yaml \
    --data $DATA/train.npz --out $OUT
CK=$(ls $OUT/checkpoint/state_*.pt | sort -t_ -k2 -n | tail -1)
mkdir -p models/reinflow/$TASK
[ -e models/reinflow/$TASK/state_2000.pt ] && { echo "models/reinflow/$TASK/state_2000.pt exists; not overwriting"; exit 1; }
cp "$CK" models/reinflow/$TASK/state_2000.pt
cp $DATA/normalization.npz models/reinflow/$TASK/normalization.npz
echo "final checkpoint $CK -> models/reinflow/$TASK/state_2000.pt"
