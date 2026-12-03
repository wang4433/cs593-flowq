#!/bin/bash
# Image (perception) DSRL vs dual RL on ReinFlow's pretrained image ReFlow BC (flowq/img_rl.py).
#   TASK=can    sbatch scripts/submit_img_rl.sh     (configs/img_can_<method>.json for each of METHODS)
#   TASK=square METHODS=dual_aware REUSE_DSRL=runs/img_rl_X_square sbatch scripts/submit_img_rl.sh
# 1) GPU check; 2) unit tests (tests/ and tests_img/, on the real checkpoints and envs); 3) METHODS
# (default "dsrl dual"; dual_aware = dual whose correction trains on the DSRL actor's noise), seeds SEEDS
# (default 0 1 2), in parallel; 4) paired held-out evaluation (seeds 60000-60199, 200 episodes, bc /
# reshaped / dsrl on the same starts and noise) of every run without one; 5) comparison.
# REUSE_DSRL: an earlier job's output dir whose finished dsrl_s<seed> runs (same config) are copied in
# instead of retrained (their held-out evaluation runs here if they have none).
#SBATCH -A rpaleja
#SBATCH -p a30
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=img_rl
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
ROOT=/scratch/gilbreth/hmoondra/cs593_project/cs593-flowq
cd "$ROOT"
export TASK=${TASK:?set TASK=can or square} SEEDS=${SEEDS:-"0 1 2"} METHODS=${METHODS:-"dsrl dual"}
REUSE_DSRL=${REUSE_DSRL:-}
# shims/: mujoco_py stand-in for robomimic 0.3.0's import (see shims/mujoco_py/__init__.py)
export PY="$ROOT/.conda/envs/cs593-img/bin/python" PYTHONPATH="$ROOT:$ROOT/shims" NUMBA_CACHE_DIR="$ROOT/.cache/numba"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}; fi
export OUT=runs/img_rl_${SLURM_JOB_ID:-local}_$TASK
P=${SLURM_CPUS_PER_TASK:-16}
runs=$(for m in $METHODS; do for s in $SEEDS; do echo "$m $s"; done; done)
NRUNS=$(echo "$runs" | grep -c .)
T=$(( P / NRUNS )); [ "$T" -ge 1 ] || T=1
for m in $METHODS; do [ -f configs/img_${TASK}_$m.json ] || { echo "missing configs/img_${TASK}_$m.json"; exit 1; }; done
mkdir -p "$OUT"
stamp () { echo "== $(date '+%F %T') $*"; }
if [ -n "$REUSE_DSRL" ]; then
  case " $METHODS " in *" dsrl "*) echo "REUSE_DSRL and METHODS containing dsrl are exclusive"; exit 1;; esac
  for s in $SEEDS; do
    src=$REUSE_DSRL/dsrl_s$s
    [ -f "$src/img_rl.pt" ] && [ -f "$src/summary.json" ] || { echo "reuse: $src is not a finished run"; exit 1; }
    $PY - "$src/config.json" "configs/img_${TASK}_dsrl.json" "$s" <<'PY' || exit 1
import json, sys
run, cfg, seed = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), int(sys.argv[3])
cfg['dsrl']['seed'] = seed
if run != cfg:
    sys.exit(f'reuse: {sys.argv[1]} differs from {sys.argv[2]} (seed {seed})')
PY
    cp -r "$src" "$OUT/" && cp "$REUSE_DSRL/dsrl_s$s.log" "$OUT/" || { echo "reuse: copy failed for $src"; exit 1; }
    rm -f "$OUT/dsrl_s$s/heldout.json"   # re-evaluated below with this job's code, like every other run
  done
  echo "reused DSRL seeds [$SEEDS] from $REUSE_DSRL"
fi

$PY -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)" \
  || { echo "NO USABLE GPU"; exit 1; }

stamp "unit tests"
$PY -m unittest discover -s tests -v > "$OUT/tests.log" 2>&1 || { tail -30 "$OUT/tests.log"; echo "TESTS FAILED"; exit 1; }
tail -3 "$OUT/tests.log"
$PY -m unittest discover -s tests_img -v > "$OUT/tests_img.log" 2>&1 || { tail -40 "$OUT/tests_img.log"; echo "IMAGE TESTS FAILED"; exit 1; }
grep -E "spread|unexpected|reset after" "$OUT/tests_img.log"; tail -3 "$OUT/tests_img.log"

stamp "train ($TASK, image BC): [$METHODS] seeds [$SEEDS], $T threads per run on $P CPUs"
echo "$runs" | grep . | FLOWQ_TORCH_THREADS=$T OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T xargs -r -P "$NRUNS" -L 1 bash -c '
  $PY -m flowq.img_rl train --config configs/img_${TASK}_$0.json --seed $1 --device cuda \
    --out $OUT/$0_s$1 > $OUT/$0_s$1.log 2>&1 || echo "train failed: $0 s$1"'

stamp "held-out paired evaluation (seeds 60000-60199)"
for d in "$OUT"/*_s[0-9]*; do [ -d "$d" ] && [ -f "$d/img_rl.pt" ] && [ ! -f "$d/heldout.json" ] && basename "$d"; done \
  | xargs -r -P 6 -L 1 bash -c '
  $PY -m flowq.img_rl eval --checkpoint $OUT/$0/img_rl.pt --episodes 200 --seed 60000 --device cuda \
    --out $OUT/$0/heldout.json > $OUT/$0.heldout.log 2>&1 || echo "heldout failed: $0"'

stamp "comparison"
$PY - <<'EOF'
import glob, json, os, statistics as st
out = os.environ['OUT']
def arms(ev):
    return {a: ev[a] for a in ('bc', 'reshaped', 'dsrl') if isinstance(ev.get(a), dict) and 'episodes' in ev[a]}
def pairing(ev):
    # identical starts vs the BC arm (scene = simulator, image = camera, obs = features), per steered arm
    return '  starts identical: ' + '; '.join(f"{m} scene {p['scene_identical']}/{p['starts']} image {p['image_identical']} "
        f"obs {p['observation_identical']} (max |obs diff| {p['max_observation_abs_diff']:.1e})"
        for m, p in ev.get('pairing', {}).items())
print('Per-run evaluations (seeds 30000+, 100 episodes):')
for path in sorted(glob.glob(f'{out}/*_s*/summary.json')):
    s = json.load(open(path)); name = path.split('/')[-2]
    for ev in s['evaluations']:
        row = ' '.join(f"{a}={sum(e['success'] for e in v['episodes'])}/{len(v['episodes'])}" for a, v in arms(ev).items())
        print(f"  {name:8} online={ev['online_env_steps']:>6}  {row}  flow_updates={s['flow_updates']}  "
              f"mean_update_s={s['mean_update_seconds']:.3f}")
        print('    ' + pairing(ev))
print('\nHeld-out (seeds 60000-60199, 200 episodes), pooled over seeds:')
pooled, steps = {}, {}
for path in sorted(glob.glob(f'{out}/*_s*/heldout.json')):
    method = path.split('/')[-2].rsplit('_s', 1)[0]; ev = json.load(open(path))
    for arm, v in arms(ev).items():
        p = pooled.setdefault((method, arm), [0, 0]); p[0] += sum(e['success'] for e in v['episodes']); p[1] += len(v['episodes'])
        steps.setdefault((method, arm), []).extend(e['steps'] for e in v['episodes'] if e['success'])
    bc, steered = ev['bc']['episodes'], ev['dsrl']['episodes']
    gained = sum(x['success'] and not b['success'] for b, x in zip(bc, steered))
    lost = sum(b['success'] and not x['success'] for b, x in zip(bc, steered))
    print(f"  {path.split('/')[-2]:8} " + ' '.join(f"{a}={sum(e['success'] for e in v['episodes'])}/{len(v['episodes'])}"
          for a, v in arms(ev).items()) + f"  steered vs bc: gained {gained}, lost {lost}")
    print('    ' + pairing(ev))
for (method, arm), (k, n) in sorted(pooled.items()):
    s = steps[(method, arm)]
    print(f"  pooled {method:5} {arm:9} {k}/{n} = {k/n:.3f}  steps/success {st.mean(s) if s else float('nan'):.0f}")
methods = sorted({p.split('/')[-2].rsplit('_s', 1)[0] for p in glob.glob(f'{out}/*_s*/heldout.json')} - {'dsrl'})
for method in methods:
    print(f'\n{method} vs DSRL, steered arms on the same held-out starts (paired within each training seed):')
    total = [0, 0]
    for p in sorted(glob.glob(f'{out}/{method}_s*/heldout.json')):
        q = p.replace(f'/{method}_s', '/dsrl_s')
        if not os.path.exists(q):
            continue
        dual, dsrl = json.load(open(p))['dsrl']['episodes'], json.load(open(q))['dsrl']['episodes']
        gained = sum(a['success'] and not b['success'] for a, b in zip(dual, dsrl))
        lost = sum(b['success'] and not a['success'] for a, b in zip(dual, dsrl))
        total[0] += gained; total[1] += lost
        print(f"  {p.split('/')[-2]}: {method}-only successes {gained}, dsrl-only successes {lost}")
    print(f"  all seeds: {method}-only {total[0]}, dsrl-only {total[1]}")
print('\nFinal flow correction (last logged update of each dual run):')
for p in sorted(glob.glob(f'{out}/dual*_s*/updates.jsonl')):
    u = json.loads(open(p).readlines()[-1])
    print(f"  {p.split('/')[-2]}: " + ' '.join(f"{k}={u[k]:.4g}" for k in ('flow_tau', 'flow_kl_cap', 'flow_weight_kl',
          'flow_displacement_mean', 'flow_displacement_max', 'flow_weight_ess') if u.get(k) is not None))
EOF
stamp "done: $OUT"
