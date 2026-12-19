#!/usr/bin/env bash
# Day 11 (waits for day 10): small-model size ladder, Qwen2.5 0.5B and 3B (1.5B and 7B are done), then 7B fresh seeds.
S=training/logs/chain_day11_status.log
source /d/Chetan_Gadhiya-Nuclei/pipeline/common_chain.sh
echo "$(date '+%F %T') CHAIN DAY11 WAITING" >> $S
until grep -q "CHAIN DAY10 DONE" training/logs/chain_day10_status.log; do sleep 60; done
echo "$(date '+%F %T') CHAIN DAY11 START" >> $S
track q05 "model.name=Qwen/Qwen2.5-0.5B-Instruct"
track q3b "model.name=Qwen/Qwen2.5-3B-Instruct"
M7="model.name=Qwen/Qwen2.5-7B-Instruct model.load_in_4bit=true"
has training/runs/eval_llm/q7b-zeroshot-fresh/results.md || run eval_q7b-zeroshot-fresh $PY -m training.evaluate_llm --run-name q7b-zeroshot-fresh --set $M7 label=q7b-zeroshot-fresh "$FRESH"
has training/runs/eval_llm/q7b-sft-fresh/results.md || run eval_q7b-sft-fresh $PY -m training.evaluate_llm --run-name q7b-sft-fresh --set $M7 adapter=training/runs/sft/q7b-sft/adapter label=q7b-sft-fresh "$FRESH"
echo "$(date '+%F %T') CHAIN DAY11 DONE" >> $S
