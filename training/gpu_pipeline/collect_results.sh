#!/usr/bin/env bash
# Copy the small result files (no checkpoints) from training/runs into the tracked folder results/gpu-2026-12.
cd /d/Chetan_Gadhiya-Nuclei/open-env-nuclei
R=results/gpu-2026-12
mkdir -p $R
for d in training/runs/{ppo,ppo_optuna,sft,sft_optuna,grpo,eval_llm,fe_benchmark}/*/; do
  [ -d "$d" ] || continue
  rel=${d#training/runs/}; mkdir -p "$R/$rel"
  for f in "$d"*; do
    case "$(basename "$f")" in
      checkpoints|study.db|sb3_model.zip|trial_*) continue ;;
    esac
    cp -r "$f" "$R/$rel"
  done
done
du -sh $R
