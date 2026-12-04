#!/bin/bash
#SBATCH -A rpaleja
#SBATCH -p a100-40gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --job-name=light_tests
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Light RL smoke test: tests_light on CPU (needs the prepared data in data/light), then, with DEVICE=cuda
# (default), a few CUDA learner updates per task and method. Runs under sbatch or plain bash; see
# docs/LIGHT_RL.md. Same PY / FLOWQ_ROOT / DEVICE variables as scripts/submit_light.sh.
set -euo pipefail
if [ -n "${FLOWQ_ROOT:-}" ]; then ROOT=$FLOWQ_ROOT
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/flowq/light_rl.py" ]; then ROOT=$SLURM_SUBMIT_DIR
else ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); fi
[ -f "$ROOT/flowq/light_rl.py" ] || { echo "Repository not found at $ROOT; set FLOWQ_ROOT"; exit 1; }
cd "$ROOT"
if [ -z "${PY:-}" ]; then
  if [ -x .venv-light/bin/python ]; then PY="$ROOT/.venv-light/bin/python"; else PY=python3; fi
fi
DEVICE=${DEVICE:-cuda}
export PYTHONPATH=.:tests_light OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy
echo "repo $ROOT | python $PY | device $DEVICE"
"$PY" -m unittest test_light test_chain_objective -v
if [ "$DEVICE" = cuda ]; then
# Also exercise a CUDA update with the actual production dimensions for each task.
"$PY" - <<'PY'
import json,torch
from flowq.flow import Flow,freeze,DTYPE
from flowq.light_rl import make_learner
assert torch.cuda.is_available(), 'CUDA unavailable (use DEVICE=cpu)'
torch.set_num_threads(1)
for task,h in [('pusht',4),('pointmaze',1)]:
 c=json.load(open(f'configs/{task}_light.json'))['learner']
 f=freeze(Flow(6,2*h,hidden=16,hybrid=False,max_velocity=6.).cuda())
 s=torch.zeros(8,7,dtype=DTYPE,device='cuda')
 batch=(s,torch.zeros(8,2*h,dtype=DTYPE,device='cuda'),torch.zeros(8,dtype=DTYPE,device='cuda'),s,torch.zeros(8,dtype=DTYPE,device='cuda'))
 for method in ('dsrl','dual','dual_aware','gated'):
  l=make_learner(f,c,method)
  for _ in range(5): m=l.update(batch)
  assert method!='dual' or l.flow_updates==1
  print(task,method,'CUDA updates passed',flush=True)
PY
fi
