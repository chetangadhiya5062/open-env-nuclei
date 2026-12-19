#!/usr/bin/env bash
# CPU-only studies of the trained small agents (no GPU): speed, memory and score at fp32 / int8 (PyTorch) and as
# GGUF files from 16-bit down to 2-bit (llama.cpp). Run while nothing else uses the CPU. Needs the converter
# environment ../venv-quant and llama.cpp in ../tools (RESUME.md, step 6); the GGUF part is skipped without them.
S=training/logs/cpu_study_status.log
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export CUDA_VISIBLE_DEVICES=-1
W=$(dirname "$REPO"); QPY=$W/venv-quant/Scripts/python.exe; [ -x "$QPY" ] || QPY=$W/venv-quant/bin/python
SEEDS="900 901 902 903 904 905 906 907 908 909"
for spec in "Qwen/Qwen2.5-0.5B-Instruct training/runs/sft/q05-sft/adapter" \
            "Qwen/Qwen2.5-0.5B-Instruct training/runs/grpo/q05-grpo-la-onpol/adapter" \
            "HuggingFaceTB/SmolLM2-360M-Instruct training/runs/sft/sm360-sft/adapter" \
            "Qwen/Qwen2.5-1.5B-Instruct training/runs/sft/q15-sft/adapter" \
            "Qwen/Qwen2.5-1.5B-Instruct training/runs/grpo/q15-grpo-la-onpol-s43/adapter" \
            "Qwen/Qwen2.5-3B-Instruct training/runs/sft/q3b-sft/adapter"; do
  set -- $spec; lab=$(basename $(dirname $2)); has $2/adapter_model.safetensors || continue
  has results/gpu-2026-12/cpu_deploy/${lab}_int8.json || run cpu_$lab $PY -m training.analysis.cpu_deploy \
    --model $1 --adapter $2 --precisions fp32 int8 --tasks easy-clean medium-clean hard-clean --seeds $SEEDS --threads 8
  [ -x "$QPY" ] && [ -d "$W/tools/llama-bin" ] || continue
  has training/runs/gguf/$lab-Q2_K.gguf || run gguf_$lab $QPY -m training.analysis.quantize_gguf --model $1 --adapter $2 \
    --types Q8_0 Q5_K_M Q4_K_M Q3_K_M Q2_K --keep-f16
  for t in F16 Q8_0 Q5_K_M Q4_K_M Q3_K_M Q2_K; do f=training/runs/gguf/$lab-$t.gguf
    has $f && ! has results/gpu-2026-12/cpu_deploy/${lab}_gguf-$t.json && run gguf_eval_${lab}_$t $PY -m training.analysis.cpu_deploy \
      --gguf $f --tasks easy-clean medium-clean hard-clean --seeds $SEEDS --threads 8
  done
done
echo "$(date '+%F %T') CPU STUDY DONE" >> $S
