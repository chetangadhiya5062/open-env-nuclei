# Source before every job: `source training/gpu_pipeline/env.sh` (Windows Git Bash or Linux).
# Paths are worked out from this file's location, so the repo can live anywhere. Model downloads go to
# <folder above the repo>/hf_cache unless HF_HOME is already set.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export HF_HOME=${HF_HOME:-$(dirname "$REPO")/hf_cache}
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
unset CUDA_VISIBLE_DEVICES  # an inherited value once sent a whole night's run to the CPU
cd "$REPO"
if [ -x .venv/Scripts/python.exe ]; then PY=./.venv/Scripts/python.exe; else PY=./.venv/bin/python; fi
