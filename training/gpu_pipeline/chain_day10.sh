#!/usr/bin/env bash
# Day 10 (waits for day 9): score every remaining 1.5B model on fresh seeds 900-919, including the damage metric.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day10_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" > training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
M="model.name=Qwen/Qwen2.5-1.5B-Instruct"; FRESH="seeds=[$(seq -s, 900 919)]"
echo "$(date '+%F %T') CHAIN DAY10 WAITING" >> $S
until grep -q "CHAIN DAY9 DONE" training/logs/chain_day9_status.log; do sleep 60; done
echo "$(date '+%F %T') CHAIN DAY10 START" >> $S
run q15_95_fresh_zeroshot $PY -m training.evaluate_llm --run-name q15-zeroshot-fresh --set $M label=q15-zeroshot-fresh "$FRESH"
for r in q15-grpo-lookahead_preserve-onpol-s42 q15-grpo-lookahead_preserve-onpol-s43 q15-grpo-lookahead_preserve-onpol-s44 q15-grpo-preserve-onpol-s42 q15-grpo-preserve-onpol-s43 q15-grpo-r2-base q15-grpo-r2-cont q15-grpo-la q15-grpo-onpol q15-grpo-base-long; do
  [ -f training/runs/eval_llm/$r-fresh/results.md ] || run q15_95_fresh_$r $PY -m training.evaluate_llm --run-name $r-fresh --set $M adapter=training/runs/grpo/$r/adapter label=$r-fresh "$FRESH"
done
echo "$(date '+%F %T') CHAIN DAY10 DONE" >> $S
