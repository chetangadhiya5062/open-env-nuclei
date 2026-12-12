#!/usr/bin/env bash
# Day 9 (waits for day 8): the first guarded run scored 0.643 on hard-clean. Separate the two guards and combine the
# preservation guard with the lookahead reward, the best recipe so far. On-policy states as in day 5.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day9_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" > training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
M="model.name=Qwen/Qwen2.5-1.5B-Instruct"
G="model.adapter=null train.learning_rate=2.0e-5 train.temperature=1.0 train.beta=0.0 train.epsilon_high=0.28 train.save_steps=100"
EX='data.extra_train=["training/runs/onpolicy/g600_hard.jsonl.gz","training/runs/onpolicy/g200_hard.jsonl.gz","training/runs/onpolicy/g200_med.jsonl.gz"]'
echo "$(date '+%F %T') CHAIN DAY9 WAITING" >> $S
until grep -q "CHAIN DAY8 DONE" training/logs/chain_day8_status.log; do sleep 60; done
echo "$(date '+%F %T') CHAIN DAY9 START" >> $S
for spec in lookahead_preserve:42 preserve:42 lookahead_preserve:43 preserve:43 lookahead_preserve:44; do
  k=${spec%:*}; s=${spec#*:}; r=q15-grpo-$k-onpol-s$s
  run q15_90_$r $PY -m training.train_grpo --run-name $r --set $M $G reward.kind=$k seed=$s data.limit_train=600 "$EX"
  run q15_91_eval_$r $PY -m training.evaluate_llm --run-name $r --set $M adapter=training/runs/grpo/$r/adapter label=$r
done
echo "$(date '+%F %T') CHAIN DAY9 DONE" >> $S
