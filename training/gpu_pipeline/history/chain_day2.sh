#!/usr/bin/env bash
# Day-2 chain (runs unattended): 1.5B GRPO + eval, then the full 7B 4-bit track.
P=/d/Chetan_Gadhiya-Nuclei/pipeline
cd /d/Chetan_Gadhiya-Nuclei/open-env-nuclei
TAG=q15 MODEL_SET="model.name=Qwen/Qwen2.5-1.5B-Instruct" GRPO_LIMIT=800 \
  SKIP="20_eval_zeroshot 21_tune_sft 22_train_sft 23_eval_sft" bash $P/gpu_track.sh
# 7B: SFT hyper-parameters reused from the 1.5B search (no separate search: ~4x slower per step),
# 300 SFT steps (the 1.5B validation loss had already flattened by step ~100).
Q15=$(./.venv/Scripts/python.exe -c "import json;print(' '.join(json.load(open('training/runs/sft_optuna/q15-search/best.json'))['set_args']))")
TAG=q7b MODEL_SET="model.name=Qwen/Qwen2.5-7B-Instruct model.load_in_4bit=true" GRPO_LIMIT=400 \
  SFT_EXTRA="$Q15 train.max_steps=300 train.eval_steps=100 train.save_steps=100" \
  SKIP="21_tune_sft" bash $P/gpu_track.sh
echo "$(date '+%F %T') CHAIN DAY2 DONE" >> training/logs/chain_day2_status.log
