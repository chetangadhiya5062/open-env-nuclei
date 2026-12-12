#!/usr/bin/env bash
# Follow-up GRPO ablations, started after chain_day2 finishes.
# Finding that motivates them: GRPO from the SFT adapter had frac_reward_zero_std = 1 on 34/36 logged steps
# (all 8 samples identical -> zero advantage -> no learning). Two fixes are tested:
#   (a) GRPO straight from the base model with a fresh LoRA (zero-shot replies vary a lot -> real reward signal)
#   (b) GRPO from the SFT adapter with a higher sampling temperature (1.3) to restore diversity
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day3_status.log
until grep -q "CHAIN DAY2 DONE" training/logs/chain_day2_status.log 2>/dev/null; do sleep 120; done
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" > training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
M="model.name=Qwen/Qwen2.5-1.5B-Instruct"
run q15_30_grpo_from_base $PY -m training.train_grpo --run-name q15-grpo-base --set $M model.adapter=null data.limit_train=800 train.learning_rate=2.0e-5 train.temperature=1.0
run q15_31_eval_grpo_from_base $PY -m training.evaluate_llm --run-name q15-grpo-base --set $M adapter=training/runs/grpo/q15-grpo-base/adapter label=q15-grpo-base
run q15_32_grpo_sft_t13 $PY -m training.train_grpo --run-name q15-grpo-t13 --set $M model.adapter=training/runs/sft/q15-sft/adapter data.limit_train=800 train.temperature=1.3
run q15_33_eval_grpo_sft_t13 $PY -m training.evaluate_llm --run-name q15-grpo-t13 --set $M adapter=training/runs/grpo/q15-grpo-t13/adapter label=q15-grpo-t13
echo "$(date '+%F %T') CHAIN DAY3 DONE" >> $S
