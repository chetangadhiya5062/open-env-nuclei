#!/usr/bin/env bash
# Day 4: does RL alone (GRPO from the base model, no demonstrations) reach the expert with 3x the prompts?
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day4_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" > training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
M="model.name=Qwen/Qwen2.5-1.5B-Instruct"
run q15_40_grpo_from_base_long $PY -m training.train_grpo --run-name q15-grpo-base-long --set $M model.adapter=null data.limit_train=2400 train.learning_rate=2.0e-5 train.temperature=1.0 train.save_steps=150
run q15_41_eval_grpo_from_base_long $PY -m training.evaluate_llm --run-name q15-grpo-base-long --set $M adapter=training/runs/grpo/q15-grpo-base-long/adapter label=q15-grpo-base-long
echo "$(date '+%F %T') CHAIN DAY4 DONE" >> $S
