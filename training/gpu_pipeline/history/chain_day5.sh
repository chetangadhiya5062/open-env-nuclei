#!/usr/bin/env bash
# Day 5: fix GRPO on hard-clean. Two changes, tested as an ablation:
#   (1) lookahead reward = step reward + return of the rule-based expert continuing (Monte Carlo Q^expert(s,a)),
#       so `finish` and wasted/repeated steps are priced correctly;
#   (2) on-policy states: add the states GRPO policies actually visit (incl. their loops) to the prompt set.
# All runs: GRPO from the base 1.5B model, beta 0, clip-higher (epsilon_high 0.28), lr 2e-5, temp 1.0, ~300 steps.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day5_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" > training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
M="model.name=Qwen/Qwen2.5-1.5B-Instruct"
G="model.adapter=null train.learning_rate=2.0e-5 train.temperature=1.0 train.beta=0.0 train.epsilon_high=0.28 train.save_steps=100"
OP=training/runs/onpolicy
echo "$(date '+%F %T') CHAIN DAY5 START" >> $S
run q15_50_collect_g600_hard $PY -m training.collect_onpolicy --adapter training/runs/grpo/q15-grpo-base-long/adapter --task hard-clean --seeds 1100 1125 --max-states 12 --out $OP/g600_hard.jsonl.gz
run q15_51_collect_g200_hard $PY -m training.collect_onpolicy --adapter training/runs/grpo/q15-grpo-base/adapter --task hard-clean --seeds 1125 1150 --max-states 12 --out $OP/g200_hard.jsonl.gz
run q15_52_collect_g200_med $PY -m training.collect_onpolicy --adapter training/runs/grpo/q15-grpo-base/adapter --task medium-clean --seeds 1100 1110 --max-states 12 --out $OP/g200_med.jsonl.gz
EX='data.extra_train=["training/runs/onpolicy/g600_hard.jsonl.gz","training/runs/onpolicy/g200_hard.jsonl.gz","training/runs/onpolicy/g200_med.jsonl.gz"]'
# B: lookahead + on-policy states (main candidate)
run q15_53_grpo_la_onpol $PY -m training.train_grpo --run-name q15-grpo-la-onpol --set $M $G reward.kind=lookahead data.limit_train=600 "$EX"
run q15_54_eval_grpo_la_onpol $PY -m training.evaluate_llm --run-name q15-grpo-la-onpol --set $M adapter=training/runs/grpo/q15-grpo-la-onpol/adapter label=q15-grpo-la-onpol
# A: lookahead only (original expert-trajectory states)
run q15_55_grpo_la $PY -m training.train_grpo --run-name q15-grpo-la --set $M $G reward.kind=lookahead data.limit_train=1200
run q15_56_eval_grpo_la $PY -m training.evaluate_llm --run-name q15-grpo-la --set $M adapter=training/runs/grpo/q15-grpo-la/adapter label=q15-grpo-la
# C: on-policy states only (step reward), to separate the two effects
run q15_57_grpo_onpol $PY -m training.train_grpo --run-name q15-grpo-onpol --set $M $G reward.kind=step data.limit_train=600 "$EX"
run q15_58_eval_grpo_onpol $PY -m training.evaluate_llm --run-name q15-grpo-onpol --set $M adapter=training/runs/grpo/q15-grpo-onpol/adapter label=q15-grpo-onpol
echo "$(date '+%F %T') CHAIN DAY5 DONE" >> $S
