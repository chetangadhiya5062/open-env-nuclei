#!/usr/bin/env bash
# GPU track for one base model:
#   zero-shot eval -> SFT Optuna search -> final SFT -> eval -> GRPO from SFT adapter -> eval
# usage: TAG=q15 MODEL_SET="" SFT_TRIALS=16 GRPO_LIMIT=1200 bash gpu_track.sh
#        TAG=q7b MODEL_SET="model.name=Qwen/Qwen2.5-7B-Instruct model.load_in_4bit=true" ...
source /d/Chetan_Gadhiya-Nuclei/run_env.sh
TAG=${TAG:?}; MODEL_SET=${MODEL_SET:-}; SFT_TRIALS=${SFT_TRIALS:-16}; GRPO_LIMIT=${GRPO_LIMIT:-null}
SFT_EXTRA=${SFT_EXTRA:-}; GRPO_EXTRA=${GRPO_EXTRA:-}; SKIP=${SKIP:-}
STATUS=training/logs/gpu_track_${TAG}_status.log
step() { local name=$1; shift
  if [[ " $SKIP " == *" $name "* ]]; then echo "$(date '+%F %T') SKIP  $name" >> $STATUS; return 0; fi
  echo "$(date '+%F %T') START $name: $*" >> $STATUS
  "$@" > training/logs/${TAG}_$name.log 2>&1; local rc=$?
  echo "$(date '+%F %T') END   $name rc=$rc" >> $STATUS; return $rc; }
best_args() { $PY -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))['set_args']))" "$1"; }

step 20_eval_zeroshot $PY -m training.evaluate_llm --run-name ${TAG}-zeroshot --set $MODEL_SET label=${TAG}-zeroshot
step 21_tune_sft $PY -m training.tune_sft --run-name ${TAG}-search --set n_trials=$SFT_TRIALS base_overrides.train.max_steps=${SFT_TUNE_STEPS:-100} base_overrides.data.limit_val=${SFT_TUNE_VAL:-200} \
  $( [ -n "$MODEL_SET" ] && for a in $MODEL_SET; do echo "base_overrides.$a"; done )
SFT_ARGS=""
[ -f training/runs/sft_optuna/${TAG}-search/best.json ] && SFT_ARGS=$(best_args training/runs/sft_optuna/${TAG}-search/best.json)
echo "SFT best args: $SFT_ARGS" >> $STATUS
step 22_train_sft $PY -m training.train_sft --run-name ${TAG}-sft --set $MODEL_SET $SFT_ARGS $SFT_EXTRA
step 23_eval_sft $PY -m training.evaluate_llm --run-name ${TAG}-sft --set $MODEL_SET adapter=training/runs/sft/${TAG}-sft/adapter label=${TAG}-sft
step 24_train_grpo $PY -m training.train_grpo --run-name ${TAG}-grpo --set $MODEL_SET model.adapter=training/runs/sft/${TAG}-sft/adapter data.limit_train=$GRPO_LIMIT $GRPO_EXTRA
step 25_eval_grpo $PY -m training.evaluate_llm --run-name ${TAG}-grpo --set $MODEL_SET adapter=training/runs/grpo/${TAG}-grpo/adapter label=${TAG}-grpo
echo "$(date '+%F %T') GPU TRACK $TAG DONE" >> $STATUS
