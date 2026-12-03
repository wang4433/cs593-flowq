#!/bin/bash
#SBATCH -A rpaleja
#SBATCH -p a100-40gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=render_media
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Behaviour videos and filmstrips for all methods (render_media.py), then rebuild the result tables.
#   sbatch [--dependency=afterok:<jobs>] final_results/scripts/render_media.sh   (from the repo root;
#   DOMAINS="state image light" by default; videos/filmstrips go to final_results/media/)
set -uo pipefail
R=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}   # repo root
FR=$R/final_results
cd "$R"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MINARI_DATASETS_PATH=$R/data/light/minari NUMBA_CACHE_DIR=$R/.cache/numba
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}; fi
for d in ${DOMAINS:-state image light}; do
  case $d in
    state) PY=$R/.conda/envs/cs593-gpu/bin/python; PP=$R ;;
    image) PY=$R/.conda/envs/cs593-img/bin/python; PP=$R:$R/shims ;;
    light) PY=$R/.venv-light/bin/python; PP=$R ;;
  esac
  echo "== $(date '+%F %T') $d"
  PYTHONPATH=$PP $PY $FR/scripts/render_media.py $d || echo "render $d exited with an error"
done
python3 $FR/scripts/build_results.py
echo "== $(date '+%F %T') done"
