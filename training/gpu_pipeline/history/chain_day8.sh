#!/usr/bin/env bash
# Day 8 (waits for day 7): GRPO with the guarded, expert-free reward. Three training seeds with on-policy states, one
# run without them. Then score the main models on fresh seeds 900-919.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day8_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" > training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
M="model.name=Qwen/Qwen2.5-1.5B-Instruct"
G="model.adapter=null train.learning_rate=2.0e-5 train.temperature=1.0 train.beta=0.0 train.epsilon_high=0.28 train.save_steps=100 reward.kind=guarded"
EX='data.extra_train=["training/runs/onpolicy/g600_hard.jsonl.gz","training/runs/onpolicy/g200_hard.jsonl.gz","training/runs/onpolicy/g200_med.jsonl.gz"]'
ev() { run $1 $PY -m training.evaluate_llm --run-name $2 --set $M adapter=training/runs/grpo/$2/adapter label=$2; }
echo "$(date '+%F %T') CHAIN DAY8 WAITING" >> $S
until grep -q "CHAIN DAY7 DONE" training/logs/chain_day7_status.log; do sleep 60; done
echo "$(date '+%F %T') CHAIN DAY8 START" >> $S
for s in 42 43 44; do
  run q15_80_grpo_guard_onpol_s$s $PY -m training.train_grpo --run-name q15-grpo-guard-onpol-s$s --set $M $G seed=$s data.limit_train=600 "$EX"
  ev q15_81_eval_grpo_guard_onpol_s$s q15-grpo-guard-onpol-s$s
done
run q15_82_grpo_guard $PY -m training.train_grpo --run-name q15-grpo-guard --set $M $G data.limit_train=1200
ev q15_83_eval_grpo_guard q15-grpo-guard
FRESH="seeds=[$(seq -s, 900 919)]"
run q15_84_fresh_sft $PY -m training.evaluate_llm --run-name q15-sft-fresh --set $M adapter=training/runs/sft/q15-sft/adapter label=q15-sft-fresh "$FRESH"
for r in q15-grpo-base q15-grpo-ctrl q15-grpo-la-onpol q15-grpo-la-onpol-s43 q15-grpo-la-onpol-s44 q15-grpo-guard-onpol-s42 q15-grpo-guard-onpol-s43 q15-grpo-guard-onpol-s44 q15-grpo-guard; do
  run q15_85_fresh_$r $PY -m training.evaluate_llm --run-name $r-fresh --set $M adapter=training/runs/grpo/$r/adapter label=$r-fresh "$FRESH"
done
echo "$(date '+%F %T') CHAIN DAY8 DONE" >> $S
