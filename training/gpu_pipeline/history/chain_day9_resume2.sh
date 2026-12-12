#!/usr/bin/env bash
# Day 9, crash-safe: skips finished steps, continues an interrupted run from its newest checkpoint (saved every 50 steps),
# then day 10. Safe to start again after any shutdown.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day9_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" >> training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
M="model.name=Qwen/Qwen2.5-1.5B-Instruct"
G="model.adapter=null train.learning_rate=2.0e-5 train.temperature=1.0 train.beta=0.0 train.epsilon_high=0.28 train.save_steps=50 resume=true"
EX='data.extra_train=["training/runs/onpolicy/g600_hard.jsonl.gz","training/runs/onpolicy/g200_hard.jsonl.gz","training/runs/onpolicy/g200_med.jsonl.gz"]'
echo "$(date '+%F %T') CHAIN DAY9 RESUMED (crash-safe)" >> $S
for spec in preserve:42 lookahead_preserve:43 preserve:43 lookahead_preserve:44; do
  k=${spec%:*}; s=${spec#*:}; r=q15-grpo-$k-onpol-s$s
  [ -f training/runs/grpo/$r/adapter/adapter_model.safetensors ] || \
    run q15_90_$r $PY -m training.train_grpo --run-name $r --set $M $G reward.kind=$k seed=$s data.limit_train=600 "$EX"
  [ -f training/runs/eval_llm/$r/results.md ] || \
    run q15_91_eval_$r $PY -m training.evaluate_llm --run-name $r --set $M adapter=training/runs/grpo/$r/adapter label=$r
done
echo "$(date '+%F %T') CHAIN DAY9 DONE" >> $S
exec bash /d/Chetan_Gadhiya-Nuclei/pipeline/chain_day10.sh
