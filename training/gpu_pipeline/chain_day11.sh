#!/usr/bin/env bash
# Day 11 (waits for day 10): small-language-model size ladder, Qwen2.5 0.5B and 3B (1.5B and 7B are done).
# Per size: zero-shot, SFT (1.5B search's hyper-parameters, 300 steps, like 7B), GRPO from base with the round-1 recipe
# (lookahead reward + on-policy states), each scored on test seeds 0-9 and fresh seeds 900-919 with the damage metric.
# Then fresh-seed scores for 7B zero-shot and SFT. Crash-safe: finished steps are skipped, GRPO resumes from checkpoints.
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
S=training/logs/chain_day11_status.log
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" >> training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
FRESH="seeds=[$(seq -s, 900 919)]"
Q15=$($PY -c "import json;print(' '.join(json.load(open('training/runs/sft_optuna/q15-search/best.json'))['set_args']))")
G="model.adapter=null train.learning_rate=2.0e-5 train.temperature=1.0 train.beta=0.0 train.epsilon_high=0.28 train.save_steps=50 resume=true reward.kind=lookahead data.limit_train=600"
EX='data.extra_train=["training/runs/onpolicy/g600_hard.jsonl.gz","training/runs/onpolicy/g200_hard.jsonl.gz","training/runs/onpolicy/g200_med.jsonl.gz"]'
# ev <run-name> <model settings> [adapter]: score on seeds 0-9 and on fresh seeds, skipping what exists
ev() { local r=$1 m=$2 a=${3:-}; local A=""; [ -n "$a" ] && A="adapter=$a"
  [ -f training/runs/eval_llm/$r/results.md ] || run eval_$r $PY -m training.evaluate_llm --run-name $r --set $m $A label=$r
  [ -f training/runs/eval_llm/$r-fresh/results.md ] || run eval_$r-fresh $PY -m training.evaluate_llm --run-name $r-fresh --set $m $A label=$r-fresh "$FRESH"; }
track() { local T=$1 N=$2; local M="model.name=$N"
  ev $T-zeroshot "$M"
  [ -f training/runs/sft/$T-sft/adapter/adapter_model.safetensors ] || \
    run sft_$T $PY -m training.train_sft --run-name $T-sft --set $M $Q15 train.max_steps=300 train.eval_steps=100 train.save_steps=100
  ev $T-sft "$M" training/runs/sft/$T-sft/adapter
  [ -f training/runs/grpo/$T-grpo-la-onpol/adapter/adapter_model.safetensors ] || \
    run grpo_$T $PY -m training.train_grpo --run-name $T-grpo-la-onpol --set $M $G "$EX"
  ev $T-grpo-la-onpol "$M" training/runs/grpo/$T-grpo-la-onpol/adapter; }
echo "$(date '+%F %T') CHAIN DAY11 WAITING" >> $S
until grep -q "CHAIN DAY10 DONE" training/logs/chain_day10_status.log; do sleep 60; done
echo "$(date '+%F %T') CHAIN DAY11 START" >> $S
track q05 Qwen/Qwen2.5-0.5B-Instruct
track q3b Qwen/Qwen2.5-3B-Instruct
M7="model.name=Qwen/Qwen2.5-7B-Instruct model.load_in_4bit=true"
[ -f training/runs/eval_llm/q7b-zeroshot-fresh/results.md ] || run eval_q7b-zeroshot-fresh $PY -m training.evaluate_llm --run-name q7b-zeroshot-fresh --set $M7 label=q7b-zeroshot-fresh "$FRESH"
[ -f training/runs/eval_llm/q7b-sft-fresh/results.md ] || run eval_q7b-sft-fresh $PY -m training.evaluate_llm --run-name q7b-sft-fresh --set $M7 adapter=training/runs/sft/q7b-sft/adapter label=q7b-sft-fresh "$FRESH"
echo "$(date '+%F %T') CHAIN DAY11 DONE" >> $S
