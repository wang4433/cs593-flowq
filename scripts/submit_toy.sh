#!/bin/bash
# Toy test of chunk DSRL / dual RL with known true values (flowq/toy.py, configs/toy.json). CPU only.
# 1) toy BC flow (~1-2 min); 2) every arm x seed in parallel, one thread each; 3) summary: success by
# region, learning curves, critic ranking of BC candidates, and the correction target's success under
# the true vs the learned values.
# standby QOS: idle GPUs outside the account quota (the group's single A30 is often taken), 4 h max;
# override with sbatch --qos=normal. Optional: ARMS="dsrl dual_klcap" SEEDS="0 1 2" CONFIG=configs/toy.json
#SBATCH -A rpaleja
#SBATCH -p a30
#SBATCH --qos=standby
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:30:00
#SBATCH --job-name=toy
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
ROOT=/scratch/gilbreth/hmoondra/cs593_project/cs593-flowq
cd "$ROOT"
export PY="$ROOT/.conda/envs/cs593/bin/python" PYTHONPATH="$ROOT" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FLOWQ_TORCH_THREADS=1
export CONFIG=${CONFIG:-configs/toy.json} OUT=runs/toy_$SLURM_JOB_ID
SEEDS=${SEEDS:-"0 1 2"}
ARMS=${ARMS:-$($PY -c "import json, os; print(' '.join(json.load(open(os.environ['CONFIG']))['arms']))")}
P=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$OUT"
stamp () { echo "== $(date '+%F %T') $*"; }

stamp "toy BC flow ($CONFIG)"
$PY -m flowq.toy bc --config "$CONFIG" --out "$OUT/bc" > "$OUT/bc.log" 2>&1 || { tail -20 "$OUT/bc.log"; echo "BC FAILED"; exit 1; }
tail -1 "$OUT/bc.log"

stamp "train: arms [$ARMS] x seeds [$SEEDS], $P in parallel"
for a in $ARMS; do for s in $SEEDS; do echo "$a $s"; done; done | xargs -P "$P" -L 1 bash -c '
  $PY -m flowq.toy train --config "$CONFIG" --arm $0 --seed $1 --flow "$OUT/bc/flow.pt" --out "$OUT/$0_s$1" \
    > "$OUT/$0_s$1.log" 2>&1 || { echo "train failed: $0 s$1"; tail -5 "$OUT/$0_s$1.log"; }'

stamp "summary"
$PY -m flowq.toy summarize --config "$CONFIG" --dir "$OUT"
stamp "done: $OUT"
