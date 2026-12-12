#!/usr/bin/env bash
# Day 7: make the day-5 ablation trustworthy.
#   (1) the missing 2x2 cell: step reward + expert-trajectory states with the SAME beta/clip settings;
#   (2) two more training seeds of the best cell (lookahead + on-policy states) to measure run-to-run variance.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day7_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" > training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
M="model.name=Qwen/Qwen2.5-1.5B-Instruct"
G="model.adapter=null train.learning_rate=2.0e-5 train.temperature=1.0 train.beta=0.0 train.epsilon_high=0.28 train.save_steps=100"
EX='data.extra_train=["training/runs/onpolicy/g600_hard.jsonl.gz","training/runs/onpolicy/g200_hard.jsonl.gz","training/runs/onpolicy/g200_med.jsonl.gz"]'
ev() { run $1 $PY -m training.evaluate_llm --run-name $2 --set $M adapter=training/runs/grpo/$2/adapter label=$2; }
echo "$(date '+%F %T') CHAIN DAY7 START" >> $S
run q15_70_grpo_ctrl $PY -m training.train_grpo --run-name q15-grpo-ctrl --set $M $G reward.kind=step data.limit_train=1200
ev q15_71_eval_grpo_ctrl q15-grpo-ctrl
for s in 43 44; do
  run q15_72_grpo_la_onpol_s$s $PY -m training.train_grpo --run-name q15-grpo-la-onpol-s$s --set $M $G seed=$s reward.kind=lookahead data.limit_train=600 "$EX"
  ev q15_73_eval_grpo_la_onpol_s$s q15-grpo-la-onpol-s$s
done
echo "$(date '+%F %T') CHAIN DAY7 DONE" >> $S
