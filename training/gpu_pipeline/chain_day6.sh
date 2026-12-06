#!/usr/bin/env bash
# Day 6: second DAgger round for GRPO v2 (lookahead reward). Collect the states the round-1 model
# (q15-grpo-la-onpol) visits on fresh GRPO-split seeds, aggregate with the round-1 states, then
#   (a) continue training the round-1 adapter (lr 1e-5), and
#   (b) train from the base model on the aggregated set (classic DAgger aggregation), for comparison.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day6_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" > training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
M="model.name=Qwen/Qwen2.5-1.5B-Instruct"
R1=training/runs/grpo/q15-grpo-la-onpol/adapter
OP=training/runs/onpolicy
echo "$(date '+%F %T') CHAIN DAY6 START" >> $S
run q15_60_collect_r1_hard $PY -m training.collect_onpolicy --adapter $R1 --task hard-clean --seeds 1150 1200 --max-states 8 --out $OP/r1_hard.jsonl.gz
run q15_61_collect_r1_med $PY -m training.collect_onpolicy --adapter $R1 --task medium-clean --seeds 1110 1120 --max-states 8 --out $OP/r1_med.jsonl.gz
EX='data.extra_train=["training/runs/onpolicy/g600_hard.jsonl.gz","training/runs/onpolicy/g200_hard.jsonl.gz","training/runs/onpolicy/g200_med.jsonl.gz","training/runs/onpolicy/r1_hard.jsonl.gz","training/runs/onpolicy/r1_med.jsonl.gz"]'
G="train.temperature=1.0 train.beta=0.0 train.epsilon_high=0.28 train.save_steps=100 reward.kind=lookahead data.limit_train=300"
run q15_62_grpo_r2_cont $PY -m training.train_grpo --run-name q15-grpo-r2-cont --set $M model.adapter=$R1 train.learning_rate=1.0e-5 $G "$EX"
run q15_63_eval_grpo_r2_cont $PY -m training.evaluate_llm --run-name q15-grpo-r2-cont --set $M adapter=training/runs/grpo/q15-grpo-r2-cont/adapter label=q15-grpo-r2-cont
run q15_64_grpo_r2_base $PY -m training.train_grpo --run-name q15-grpo-r2-base --set $M model.adapter=null train.learning_rate=2.0e-5 $G "$EX"
run q15_65_eval_grpo_r2_base $PY -m training.evaluate_llm --run-name q15-grpo-r2-base --set $M adapter=training/runs/grpo/q15-grpo-r2-base/adapter label=q15-grpo-r2-base
echo "$(date '+%F %T') CHAIN DAY6 DONE" >> $S
