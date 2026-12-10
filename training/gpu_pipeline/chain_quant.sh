#!/usr/bin/env bash
# Quantization study (CPU only, runs beside the GPU chains; waits for day 11's 0.5B and 3B models).
# Each trained agent -> GGUF F16 and Q8_0 / Q5_K_M / Q4_K_M / Q3_K_M / Q2_K -> score on fresh seeds 900-909, all three
# tasks, with llama.cpp on 8 CPU threads. Speeds here are measured while GPU training also runs (CPU shared): use them
# only to compare formats with each other. Skips finished steps.
S=training/logs/chain_quant_status.log
source /d/Chetan_Gadhiya-Nuclei/pipeline/common_chain.sh
QPY=/d/Chetan_Gadhiya-Nuclei/venv-quant/Scripts/python.exe   # converter environment (sentencepiece, gguf)
export CUDA_VISIBLE_DEVICES=-1
echo "$(date '+%F %T') CHAIN QUANT WAITING" >> $S
until grep -q "CHAIN DAY11 DONE" training/logs/chain_day11_status.log; do sleep 120; done
echo "$(date '+%F %T') CHAIN QUANT START" >> $S
for spec in "Qwen/Qwen2.5-0.5B-Instruct training/runs/grpo/q05-grpo-la-onpol/adapter" \
            "Qwen/Qwen2.5-1.5B-Instruct training/runs/grpo/q15-grpo-la-onpol-s43/adapter" \
            "Qwen/Qwen2.5-3B-Instruct training/runs/grpo/q3b-grpo-la-onpol/adapter"; do
  set -- $spec; lab=$(basename $(dirname $2)); has $2/adapter_model.safetensors || continue
  has training/runs/gguf/$lab-Q2_K.gguf || run gguf_$lab $QPY -m training.analysis.quantize_gguf --model $1 --adapter $2 \
    --types Q8_0 Q5_K_M Q4_K_M Q3_K_M Q2_K --keep-f16
  for t in F16 Q8_0 Q5_K_M Q4_K_M Q3_K_M Q2_K; do
    f=training/runs/gguf/$lab-$t.gguf
    has $f && ! has results/gpu-2026-12/cpu_deploy/${lab}_gguf-$t.json && run gguf_eval_${lab}_$t $PY -m training.analysis.cpu_deploy \
      --gguf $f --tasks easy-clean medium-clean hard-clean --seeds 900 901 902 903 904 905 906 907 908 909 --threads 8
  done
done
echo "$(date '+%F %T') CHAIN QUANT DONE" >> $S
