# Shared helpers for the day-11+ chains (sourced). Every step is skipped when its output exists, so a chain can be
# started again after a shutdown; GRPO continues from its newest checkpoint (saved every 50 steps).
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
run() { local name=$1; shift; echo "$(date '+%F %T') START $name: $*" >> $S
  "$@" >> training/logs/$name.log 2>&1; echo "$(date '+%F %T') END   $name rc=$?" >> $S; }
FRESH="seeds=[$(seq -s, 900 919)]"
Q15=$($PY -c "import json;print(' '.join(json.load(open('training/runs/sft_optuna/q15-search/best.json'))['set_args']))")
# round-1 recipe: GRPO from the base model, lookahead reward, expert prompts + on-policy states
G="model.adapter=null train.learning_rate=2.0e-5 train.temperature=1.0 train.beta=0.0 train.epsilon_high=0.28 train.save_steps=50 resume=true reward.kind=lookahead data.limit_train=600"
EX='data.extra_train=["training/runs/onpolicy/g600_hard.jsonl.gz","training/runs/onpolicy/g200_hard.jsonl.gz","training/runs/onpolicy/g200_med.jsonl.gz"]'
# same effective batch (32) with 8 sequences generated at a time instead of 32: for models whose memory runs out
LOWMEM="train.per_device_train_batch_size=4 train.gradient_accumulation_steps=8 train.steps_per_generation=2"
has() { [ -f "$1" ]; }
# ev <run-name> <model settings> [adapter]: score on test seeds 0-9 and on fresh seeds 900-919
ev() { local r=$1 m=$2 a=${3:-}; local A=""; [ -n "$a" ] && A="adapter=$a"
  has training/runs/eval_llm/$r/results.md || run eval_$r $PY -m training.evaluate_llm --run-name $r --set $m $A label=$r
  has training/runs/eval_llm/$r-fresh/results.md || run eval_$r-fresh $PY -m training.evaluate_llm --run-name $r-fresh --set $m $A label=$r-fresh "$FRESH"; }
sft() { local T=$1 M=$2; has training/runs/sft/$T-sft/adapter/adapter_model.safetensors || \
  run sft_$T $PY -m training.train_sft --run-name $T-sft --set $M $Q15 train.max_steps=300 train.eval_steps=100 train.save_steps=100; }
# grpo <tag> <model settings> [extra settings...]: round-1 recipe, retried with LOWMEM if it fails
grpo() { local T=$1 M=$2; shift 2; local r=$T-grpo-la-onpol
  has training/runs/grpo/$r/adapter/adapter_model.safetensors && return 0
  run grpo_$T $PY -m training.train_grpo --run-name $r --set $M $G "$EX" "$@"
  has training/runs/grpo/$r/adapter/adapter_model.safetensors || \
    run grpo_${T}_lowmem $PY -m training.train_grpo --run-name $r --set $M $G "$EX" "$@" $LOWMEM; }
# track <tag> <model settings>: untrained, SFT, round-1 GRPO, each scored
track() { local T=$1 M=$2
  ev $T-zeroshot "$M"; sft $T "$M"; ev $T-sft "$M" training/runs/sft/$T-sft/adapter
  grpo $T "$M"; ev $T-grpo-la-onpol "$M" training/runs/grpo/$T-grpo-la-onpol/adapter; }
