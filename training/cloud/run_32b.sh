#!/usr/bin/env bash
# Train Qwen2.5-32B on a rented cloud GPU (written for a Nebius VM; any Ubuntu machine with one NVIDIA GPU of
# >= 48 GB works, 80 GB is comfortable). 4-bit QLoRA, the same recipes as the smaller models:
#   sft       expert examples (SFT), 300 steps, hyper-parameters from the 1.5B search
#   grpo      round-1 RL recipe from the base model: lookahead reward + on-policy states, 322 steps
#   eval_*    test seeds 0-9 and fresh seeds 900-919, with the damage metric
# Safe to run again after the machine stops (spot / preemptible): finished steps are skipped and training
# continues from its newest checkpoint (every 50 steps). Run it inside tmux or with nohup:
#   nohup bash run_32b.sh > run_32b.out 2>&1 &
#   STEPS="setup sft eval_sft" bash run_32b.sh      # only some steps
# Outputs: ~/open-env-nuclei/training/runs/{sft,grpo,eval_llm}/q32b-*, logs in training/logs, and a small
# ~/q32b_outputs.tgz (adapters + results, no checkpoints) refreshed after every step.
set -uo pipefail
STEPS=${STEPS:-"setup sft eval_sft grpo eval_grpo"}
W=$HOME/open-env-nuclei
export HF_HOME=$HOME/hf_cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PATH=$HOME/.local/bin:$PATH
want() { [[ " $STEPS " == *" $1 "* ]]; }

if want setup && [ ! -f $W/.setup_done ]; then
  command -v git >/dev/null || { sudo apt-get update -y && sudo apt-get install -y git; }
  [ -d $W ] || git clone -b gpu-runs-2026-12 https://github.com/chetangadhiya5062/open-env-nuclei.git $W
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  cd $W && uv venv -p 3.12 .venv && source .venv/bin/activate
  uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install -e ".[dev]" -r training/requirements-gpu.txt bitsandbytes==0.50.2 psutil
  python -c "import torch; assert torch.cuda.is_available(); p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30), 'GiB')" || exit 1
  python - <<'PY' || exit 1
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-32B-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
PY
  touch $W/.setup_done
fi
cd $W && source .venv/bin/activate
mkdir -p training/logs; S=training/logs/cloud_32b_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" >> training/logs/$name.log 2>&1; local rc=$?; echo "$(date '+%F %T') END   $name rc=$rc" >> $S
  tar czf $HOME/q32b_outputs.tgz --exclude=checkpoints training/logs $(ls -d training/runs/*/q32b-* 2>/dev/null); return $rc; }
has() { [ -f "$1" ]; }
M="model.name=Qwen/Qwen2.5-32B-Instruct model.load_in_4bit=true"
Q15=$(python -c "import json;print(' '.join(json.load(open('results/gpu-2026-12/sft_optuna/q15-search/best.json'))['set_args']))")
O=results/gpu-2026-12/onpolicy
EX="data.extra_train=[\"$O/g600_hard.jsonl.gz\",\"$O/g200_hard.jsonl.gz\",\"$O/g200_med.jsonl.gz\"]"
G="model.adapter=null train.learning_rate=2.0e-5 train.temperature=1.0 train.beta=0.0 train.epsilon_high=0.28 train.save_steps=50 resume=true reward.kind=lookahead data.limit_train=600"
LOWMEM="train.per_device_train_batch_size=4 train.gradient_accumulation_steps=8 train.steps_per_generation=2"
FRESH="seeds=[$(seq -s, 900 919)]"
ev() { local r=$1 a=$2
  has training/runs/eval_llm/$r/results.md || run eval_$r python -m training.evaluate_llm --run-name $r --set $M adapter=$a label=$r
  has training/runs/eval_llm/$r-fresh/results.md || run eval_$r-fresh python -m training.evaluate_llm --run-name $r-fresh --set $M adapter=$a label=$r-fresh "$FRESH"; }
SFT=training/runs/sft/q32b-sft/adapter; RL=training/runs/grpo/q32b-grpo-la-onpol/adapter
echo "$(date '+%F %T') RUN $STEPS" >> $S
want sft && ! has $SFT/adapter_model.safetensors && run sft_q32b python -m training.train_sft --run-name q32b-sft --set $M $Q15 \
  train.max_steps=300 train.eval_steps=50 train.save_steps=50 data.limit_val=200 resume=true
want eval_sft && has $SFT/adapter_model.safetensors && ev q32b-sft $SFT
if want grpo && ! has $RL/adapter_model.safetensors; then
  run grpo_q32b python -m training.train_grpo --run-name q32b-grpo-la-onpol --set $M $G "$EX"
  has $RL/adapter_model.safetensors || run grpo_q32b_lowmem python -m training.train_grpo --run-name q32b-grpo-la-onpol --set $M $G "$EX" $LOWMEM
fi
want eval_grpo && has $RL/adapter_model.safetensors && ev q32b-grpo-la-onpol $RL
echo "$(date '+%F %T') DONE $STEPS" >> $S
