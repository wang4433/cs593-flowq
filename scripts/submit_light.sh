#!/bin/bash
#SBATCH -A rpaleja
#SBATCH -p a100-40gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --job-name=light_rl
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Light RL (PushT, PointMaze, Adroit, ...): one BC checkpoint (or a reused one), then each method for
# every seed in parallel, each with a paired held-out evaluation, then comparison.json. Runs under
# sbatch or plain bash; see docs/LIGHT_RL.md.
#   sbatch [-A account -p partition] --export=ALL,TASK=pusht scripts/submit_light.sh   (from the repo root)
#   TASK=pointmaze DEVICE=cpu SEEDS="0 1" bash scripts/submit_light.sh
#   Add a method to a finished run, reusing its BC and comparing against its runs:
#   METHODS=gated FLOW=runs/light_pusht_X/bc/flow.pt BASELINE_RUN=runs/light_pusht_X TASK=pusht ...
# Environment variables:
#   TASK          configs/<TASK>_light.json (required): pusht, pointmaze, pointmaze_medium, pen_human, door_human
#   METHODS       methods to train, default "dsrl dual" (also: dual_aware, gated, joint, joint_sde, joint_sde_reg, joint_sde_slow, two_stage,
#                 two_stage_frozen, two_stage_alt, two_stage_combined)
#   DEVICE        cuda (default) | cpu
#   SEEDS         training seeds, default "0 1 2" (one run per method and seed, all started at once)
#   FLOW          existing BC checkpoint to reuse (skips BC training); default: train one in OUT/bc
#   BASELINE_RUN  earlier run directory whose <method>_s<seed> runs (same BC) join the comparison
#   STAGE1_RUN    run directory whose dsrl_s<seed>/learner.pt is stage 1 of two_stage_frozen (required for it)
#   EVAL_WORKERS  held-out evaluation processes per run; default ceil(allocated CPUs / runs)
#   PY            python to use; default .venv-light/bin/python if present, else python3
#   FLOWQ_ROOT    repository; default the sbatch submission directory, else this script's parent
#   OUT           output directory; default runs/light_<task>_<slurm job id, or local_<timestamp>>
set -euo pipefail
if [ -n "${FLOWQ_ROOT:-}" ]; then ROOT=$FLOWQ_ROOT
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/flowq/light_rl.py" ]; then ROOT=$SLURM_SUBMIT_DIR
else ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); fi
[ -f "$ROOT/flowq/light_rl.py" ] || { echo "Repository not found at $ROOT; set FLOWQ_ROOT"; exit 1; }
cd "$ROOT"
if [ -z "${PY:-}" ]; then
  if [ -x .venv-light/bin/python ]; then PY="$ROOT/.venv-light/bin/python"; else PY=python3; fi
fi
TASK=${TASK:?Set TASK (configs/<TASK>_light.json)}
METHODS=${METHODS:-"dsrl dual"}
DEVICE=${DEVICE:-cuda}
SEEDS=${SEEDS:-"0 1 2"}
FLOW=${FLOW:-}
BASELINE_RUN=${BASELINE_RUN:-}
STAGE1_RUN=${STAGE1_RUN:-}
CFG="configs/${TASK}_light.json"
# Training is one sequential process per run; the held-out evaluation splits across the remaining CPUs.
NRUNS=$(( $(wc -w <<< "$SEEDS") * $(wc -w <<< "$METHODS") ))
CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
EVAL_WORKERS=${EVAL_WORKERS:-$(( (CPUS + NRUNS - 1) / NRUNS ))}
[ -f "$CFG" ] || { echo "Missing $CFG"; exit 1; }
[ -z "$FLOW" ] || [ -f "$FLOW" ] || { echo "Missing BC checkpoint FLOW=$FLOW"; exit 1; }
[ -z "$BASELINE_RUN" ] || [ -d "$BASELINE_RUN" ] || { echo "Missing BASELINE_RUN=$BASELINE_RUN"; exit 1; }
if [[ " $METHODS " == *" two_stage_frozen "* ]]; then
  for seed in $SEEDS; do
    [ -f "${STAGE1_RUN:?two_stage_frozen needs STAGE1_RUN}/dsrl_s${seed}/learner.pt" ] \
      || { echo "Missing stage 1 $STAGE1_RUN/dsrl_s${seed}/learner.pt"; exit 1; }
  done
fi
export PYTHONPATH="$ROOT" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MINARI_DATASETS_PATH="$ROOT/data/light/minari" SDL_VIDEODRIVER=dummy
OUT=${OUT:-runs/light_${TASK}_${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}}
echo "repo $ROOT | python $PY | task $TASK | methods $METHODS | device $DEVICE | seeds $SEEDS | out $OUT" \
     "| eval workers $EVAL_WORKERS per run" \
     "${FLOW:+| reused BC $FLOW}${BASELINE_RUN:+ | baseline $BASELINE_RUN}${STAGE1_RUN:+ | stage 1 $STAGE1_RUN}"
mkdir -p "$OUT"
# Capture the actual source and environment used, including uncommitted work.
mkdir "$OUT/source"
cp flowq/{light_rl,light_data,chain_objective,dsrl,dual,flow,rl}.py "$OUT/source/"
cp "$CFG" "$OUT/config.json"
"$PY" -m pip freeze > "$OUT/packages.txt" 2>/dev/null || echo "pip freeze unavailable" > "$OUT/packages.txt"
if [ "$DEVICE" = cuda ]; then
  "$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable (use DEVICE=cpu)"; print(torch.cuda.get_device_name())'
fi
if [ -z "$FLOW" ]; then
  "$PY" -m flowq.light_rl bc --config "$CFG" --out "$OUT/bc" --device "$DEVICE" > "$OUT/bc.log" 2>&1
  FLOW="$OUT/bc/flow.pt"
else
  echo "$FLOW" > "$OUT/bc_reused.txt"
fi
pids=()
for seed in $SEEDS; do
  for method in $METHODS; do
    extra=()
    [ "$method" = two_stage_frozen ] && extra=(--stage1 "$STAGE1_RUN/dsrl_s${seed}/learner.pt")
    "$PY" -m flowq.light_rl train --config "$CFG" --flow "$FLOW" --device "$DEVICE" \
      --method "$method" --seed "$seed" --eval_workers "$EVAL_WORKERS" --out "$OUT/${method}_s${seed}" "${extra[@]}" \
      > "$OUT/${method}_s${seed}.log" 2>&1 &
    pids+=("$!")
  done
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[ "$failed" = 0 ] || { echo 'At least one run failed; inspect individual logs'; exit 1; }
"$PY" - "$OUT" "$FLOW" "$BASELINE_RUN" "$SEEDS" <<'PY'
import json,sys
from pathlib import Path
root,flow=Path(sys.argv[1]),Path(sys.argv[2]); baseline=Path(sys.argv[3]) if sys.argv[3] else None
seeds=[int(x) for x in sys.argv[4].split()]; rows=[]; bc_agreement=[]; methods_seen=set()
# D4RL normalized score, 100*(return-min)/(max-min), when the data manifest has the dataset's reference scores.
ref=json.loads((flow.parent/'bc.json').read_text())['data'].get('reference_scores') or {}
normalize=None
if ref.get('min') is not None and ref.get('max') is not None:
 normalize=lambda r: 100*(r-ref['min'])/(ref['max']-ref['min'])
def arm(v):
 out=dict(success_rate=v['success_rate'],mean_return=v['mean_return'])
 if normalize: out['normalized_score']=normalize(v['mean_return'])
 if 'gate_open' in v: out['gate_open_fraction']=v['gate_open']/max(v['decisions'],1)
 return out
flow_sha=None
for seed in seeds:
 runs=[]
 for d in [root]+([baseline] if baseline else []):
  for p in sorted(d.glob(f'*_s{seed}/summary.json')):
   method=p.parent.name.rsplit('_s',1)[0]
   if method in [m for m,_ in runs]: continue   # this run directory's own copy wins
   sha=json.loads((p.parent/'config.json').read_text())['flow_sha256']
   flow_sha=flow_sha or sha
   assert sha==flow_sha, f'{p.parent} was trained from a different BC checkpoint'
   runs.append((method,json.loads(p.read_text())))
 if not runs: continue
 first_method,first=runs[0]
 for method,s in runs:
  # Same BC, seed and warmup code: the same warmup episodes for every method of a seed. Their replay
  # (hash) and the BC arm are reported, not required to be bit-identical across processes: PushT
  # rebuilds its pymunk space every reset and its contacts differ at roundoff (job 12797031: equal
  # warmup steps, different hashes, BC-arm returns within 3e-14).
  assert s['warmup_steps']==first['warmup_steps'], f'seed {seed}: {method} warmup length differs from {first_method}'
  ea,eb=first['evaluation']['bc']['episodes'],s['evaluation']['bc']['episodes']
  assert [e['seed'] for e in ea]==[e['seed'] for e in eb] and [e['initial_state'] for e in ea]==[e['initial_state'] for e in eb]
  if method!=first_method:
   bc_agreement.append(dict(seed=seed,methods=[first_method,method],warmup_identical=s['warmup_sha256']==first['warmup_sha256'],
       identical=ea==eb,episodes=len(ea),
       success_differs=sum(x['success']!=y['success'] for x,y in zip(ea,eb)),
       max_return_diff=max(abs(x['return_sum']-y['return_sum']) for x,y in zip(ea,eb))))
  rows.append(dict(method=method,seed=seed,arms={k:arm(v) for k,v in s['evaluation'].items()}))
  methods_seen.add(method)
report=dict(methods=sorted(methods_seen),runs=rows,bc_arm_agreement=bc_agreement,reference_scores=ref or None,
            baseline_run=str(baseline) if baseline else None)
(root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
PY
