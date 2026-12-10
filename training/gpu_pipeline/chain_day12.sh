#!/usr/bin/env bash
# Day 12 (waits for day 11): Qwen2.5-32B untrained (4-bit) as the large reference; other small-model families
# (SmolLM2 1.7B and 360M, Phi-3.5-mini); Qwen2.5-14B (largest trainable here, 4-bit); CPU-only deployment test;
# then round-1 GRPO for 7B and 14B (4-bit, long).
S=training/logs/chain_day12_status.log
source /d/Chetan_Gadhiya-Nuclei/pipeline/common_chain.sh
echo "$(date '+%F %T') CHAIN DAY12 WAITING" >> $S
until grep -q "CHAIN DAY11 DONE" training/logs/chain_day11_status.log; do sleep 60; done
echo "$(date '+%F %T') CHAIN DAY12 START" >> $S
# 32B: one short check first; if memory runs out, quantise the output layer too (~1 GB less)
M32="model.name=Qwen/Qwen2.5-32B-Instruct model.load_in_4bit=true"
C=training/runs/eval_llm/q32b-check
has $C/QHEAD && M32="$M32 model.bnb_skip_modules=[]"
has $C/results.md || run q32b_check $PY -m training.evaluate_llm --run-name q32b-check --set $M32 label=q32b-check "seeds=[0]" "tasks=[easy-clean]"
if ! has $C/results.md; then
  M32="$M32 model.bnb_skip_modules=[]"
  run q32b_check_qhead $PY -m training.evaluate_llm --run-name q32b-check --set $M32 label=q32b-check "seeds=[0]" "tasks=[easy-clean]"
  has $C/results.md && echo "output layer quantised too" > $C/QHEAD
fi
has $C/results.md && ev q32b-zeroshot "$M32"
track sm17 "model.name=HuggingFaceTB/SmolLM2-1.7B-Instruct"
track sm360 "model.name=HuggingFaceTB/SmolLM2-360M-Instruct"
M14="model.name=Qwen/Qwen2.5-14B-Instruct model.load_in_4bit=true"
ev q14b-zeroshot "$M14"; sft q14b "$M14"; ev q14b-sft "$M14" training/runs/sft/q14b-sft/adapter
MPHI="model.name=microsoft/Phi-3.5-mini-instruct"
ev phi35-zeroshot "$MPHI"; sft phi35 "$MPHI"; ev phi35-sft "$MPHI" training/runs/sft/phi35-sft/adapter
# CPU-only test while nothing else runs: speed, memory and score without a GPU
for spec in "Qwen/Qwen2.5-0.5B-Instruct training/runs/grpo/q05-grpo-la-onpol/adapter" \
            "Qwen/Qwen2.5-0.5B-Instruct training/runs/sft/q05-sft/adapter" \
            "HuggingFaceTB/SmolLM2-360M-Instruct training/runs/grpo/sm360-grpo-la-onpol/adapter" \
            "Qwen/Qwen2.5-1.5B-Instruct training/runs/grpo/q15-grpo-la-onpol-s43/adapter" \
            "Qwen/Qwen2.5-3B-Instruct training/runs/grpo/q3b-grpo-la-onpol/adapter"; do
  set -- $spec; lab=$(basename $(dirname $2))
  has $2/adapter_model.safetensors && ! has results/gpu-2026-12/cpu_deploy/${lab}_int8.json && \
    run cpu_$lab $PY -m training.analysis.cpu_deploy --model $1 --adapter $2 --precisions fp32 int8 --tasks easy-clean medium-clean hard-clean --seeds 900 901 902 --threads 8
done
grpo q7b "model.name=Qwen/Qwen2.5-7B-Instruct model.load_in_4bit=true" $LOWMEM
ev q7b-grpo-la-onpol "model.name=Qwen/Qwen2.5-7B-Instruct model.load_in_4bit=true" training/runs/grpo/q7b-grpo-la-onpol/adapter
grpo q14b "$M14" $LOWMEM
ev q14b-grpo-la-onpol "$M14" training/runs/grpo/q14b-grpo-la-onpol/adapter
echo "$(date '+%F %T') CHAIN DAY12 DONE" >> $S
