#!/usr/bin/env bash
# The remaining queue, in order, for one local GPU (planned for the college RTX 6000 Ada, 48 GB). Safe to start again
# at any time: finished steps are skipped, interrupted training continues from its newest checkpoint.
#   bash training/gpu_pipeline/next_runs.sh                 # in the foreground
#   nohup bash training/gpu_pipeline/next_runs.sh &         # Linux, in the background
# Progress: training/logs/next_runs_status.log (one START/END line per step), step logs in training/logs/<step>.log.
S=training/logs/next_runs_status.log
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
echo "$(date '+%F %T') QUEUE START on $(hostname)" >> $S
# 1. size ladder (Qwen2.5): 0.5B done; 3B was interrupted during SFT
track q05 "model.name=Qwen/Qwen2.5-0.5B-Instruct"
track q3b "model.name=Qwen/Qwen2.5-3B-Instruct"
M7="model.name=Qwen/Qwen2.5-7B-Instruct model.load_in_4bit=true"
ev q7b-zeroshot "$M7"; ev q7b-sft "$M7" training/runs/sft/q7b-sft/adapter
# 2. other small-model families
track sm17 "model.name=HuggingFaceTB/SmolLM2-1.7B-Instruct"
track sm360 "model.name=HuggingFaceTB/SmolLM2-360M-Instruct"
MPHI="model.name=microsoft/Phi-3.5-mini-instruct"
ev phi35-zeroshot "$MPHI"; sft phi35 "$MPHI"; ev phi35-sft "$MPHI" training/runs/sft/phi35-sft/adapter
# 3. large models, 4-bit (QLoRA): 14B and 32B, untrained, SFT and round-1 GRPO
M14="model.name=Qwen/Qwen2.5-14B-Instruct model.load_in_4bit=true"
ev q14b-zeroshot "$M14"; sft q14b "$M14"; ev q14b-sft "$M14" training/runs/sft/q14b-sft/adapter
M32="model.name=Qwen/Qwen2.5-32B-Instruct model.load_in_4bit=true"
ev q32b-zeroshot "$M32"
# training 32B needs at least 26 GB of GPU memory; on a smaller card Windows would spill to system memory and crawl
BIG=0; [ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge 40000 ] && BIG=1
[ $BIG = 1 ] && { sft q32b "$M32"; ev q32b-sft "$M32" training/runs/sft/q32b-sft/adapter; }
# 4. round-1 GRPO for the 4-bit models (long runs)
grpo q7b "$M7"; ev q7b-grpo-la-onpol "$M7" training/runs/grpo/q7b-grpo-la-onpol/adapter
# 14B GRPO needed more than 20 GB: on the RTX 4000 Ada it spilled to system memory at 44 min/step (stopped at step 62)
[ $BIG = 1 ] && { grpo q14b "$M14"; ev q14b-grpo-la-onpol "$M14" training/runs/grpo/q14b-grpo-la-onpol/adapter; }
[ $BIG = 1 ] && { grpo q32b "$M32" $LOWMEM; ev q32b-grpo-la-onpol "$M32" training/runs/grpo/q32b-grpo-la-onpol/adapter; }
echo "$(date '+%F %T') QUEUE GPU PART DONE" >> $S
# 5. CPU-only work last, while nothing else runs: deployment test and quantization study (see RESUME.md, step 6)
bash "$(dirname "${BASH_SOURCE[0]}")/cpu_study.sh"
echo "$(date '+%F %T') QUEUE DONE" >> $S
