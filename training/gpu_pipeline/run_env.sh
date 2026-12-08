# source this before every job
export HF_HOME=/d/Chetan_Gadhiya-Nuclei/hf_cache
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
cd /d/Chetan_Gadhiya-Nuclei/open-env-nuclei
PY=./.venv/Scripts/python.exe
export HF_HUB_DISABLE_XET=1
unset CUDA_VISIBLE_DEVICES  # a value inherited from the launching shell once sent a whole night's run to the CPU
