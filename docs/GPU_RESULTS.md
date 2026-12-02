# GPU training results (December 2026)

Every number in this file comes from a run on the college GPU workstation. The run that produced each number is
named next to it, and its raw log is in `training/logs/`. Nothing is estimated or copied from elsewhere.

**Machine:** HP Z2 G9, Intel i9-14900 (32 threads), 64 GB RAM, NVIDIA RTX 4000 Ada (20 GB), Windows 11.
**Software:** Python 3.12, torch 2.11.0+cu128, transformers 5.24.1, trl 1.19.0, peft 0.22.0, bitsandbytes 0.50.2,
optuna 5.1.0, stable-baselines3 2.9.0.
**Seed protocol:** unchanged from `training/GPU_RUNBOOK.md`. The test seeds 0-9 were used only for the final
evaluations below, never for training or model selection.

## 1. Headline: data-cleaning environment, test seeds 0-9 (mean ± std over 10 seeds)

| agent | easy-clean | medium-clean | hard-clean | invalid actions | source |
|---|---|---|---|---|---|
| do-nothing | 0.854 | 0.795 | 0.608 | 0% | `ppo/final/test_results.md` |
| rule-based (hand-written expert) | 0.967 ± 0.006 | 0.960 ± 0.004 | 0.968 ± 0.003 | 0% | same |
| PPO, Optuna-tuned (2M steps) | 0.967 ± 0.005 | 0.960 ± 0.004 | 0.968 ± 0.003 | 0% | same |
| PPO, default hyper-parameters (2M steps) | 0.967 ± 0.005 | 0.960 ± 0.004 | 0.968 ± 0.003 | 0% | `ppo/default/test_results.md` |
| Qwen2.5-1.5B-Instruct, zero-shot | 0.876 ± 0.033 | 0.894 ± 0.048 | 0.669 ± 0.056 | 74.0% / 30.4% / 32.7% | `eval_llm/q15-zeroshot` |
| Qwen2.5-1.5B + LoRA SFT | 0.967 ± 0.005 | 0.960 ± 0.003 | 0.968 ± 0.003 | 0% | `eval_llm/q15-sft` |
| Qwen2.5-1.5B + SFT + GRPO | _running_ | | | | `eval_llm/q15-grpo` |
| Qwen2.5-7B-Instruct (4-bit), zero-shot | _queued_ | | | | `eval_llm/q7b-zeroshot` |
| Qwen2.5-7B (4-bit) + QLoRA SFT | _queued_ | | | | `eval_llm/q7b-sft` |
| Qwen2.5-7B (4-bit) + SFT + GRPO | _queued_ | | | | `eval_llm/q7b-grpo` |

"Improvement" (the share of the possible gain over do-nothing that an agent achieves) for the expert, PPO and the
SFT model is +0.774 / +0.806 / +0.918. Zero-shot 1.5B reaches +0.149 / +0.483 / +0.156.

### What this shows

1. **Fine-tuning fixes the small model completely on this benchmark.** Zero-shot, the 1.5B model often produces
   actions the environment rejects. 312 of its 325 first-attempt failures were the same mistake: a `fill_missing`
   action with `value` set while the strategy was not `constant`. After one epoch of LoRA SFT on expert
   demonstrations (seeds 100-699), the invalid-action rate is 0% and the scores match the expert to three decimals.
2. **Both learners hit the same ceiling.** PPO (from rewards alone) and SFT (from demonstrations) both converge to
   the hand-written rule-based policy's score on every task. The tasks are therefore solved, up to the grader's
   ceiling, by every method that learns. The benchmark can no longer separate good agents from very good ones. Harder
   tasks, or tasks the rule-based expert cannot solve, are needed to show further progress. This is the most
   important limitation of the current results.
3. **Hyper-parameter tuning did not matter for the final PPO score.** The tuned and default PPO runs end with the
   same test scores and almost the same validation improvement (0.820 vs 0.819 at 2M steps). The search mainly buys
   faster learning early on, not a better end point.

## 2. PPO hyper-parameter search (`training.tune_ppo`, run `search1`)

- 40 trials × 300k environment steps, 16 CPU environments, TPE sampler, median pruning on validation seeds 50-59.
  17 trials completed and 23 were pruned early. The search ran 4.9 h, split over two sessions: it was resumed from
  the same Optuna SQLite study after a restart, which is why the log comes in two parts (`10_tune_ppo_part1.log`,
  `10_tune_ppo.log`).
- Best validation improvement: **0.832**, with learning rate 5.9e-4, n_steps 128, batch 64, 4 epochs, gamma 0.995,
  GAE λ 0.956, clip 0.1, entropy coefficient 6.1e-4, network 128×128 (`ppo_optuna/search1/best.json`).
- Noise estimate: after the resume, the sampler proposed the first configuration again. That gave two independent
  runs of identical settings, which scored 0.690 and 0.649. A ±0.02-0.04 difference between trials is therefore
  within noise.
- Final runs with 2M steps: tuned 70 min, default 66 min (CPU). Learning curves are in `ppo/<run>/learning_curve.png`.

## 3. SFT hyper-parameter search (`training.tune_sft`, run `q15-search`)

- 8 trials × 100 optimizer steps (effective batch 16), objective = validation loss on 200 examples from validation
  seeds 60-89. Each trial took about 17 min.
- Best: learning rate 2.4e-4, LoRA r 16, α 16, dropout 0.014 (validation loss 6.7e-5).
- **Caveat:** the objective saturates. Six of the eight trials reached a validation loss below 1.5e-4, so the
  ranking between them is mostly noise. The expert's actions are deterministic, so imitating them is easy for the
  model. A better objective would be the environment score on the validation seeds, though it is more expensive to
  compute.
- The final SFT run was 1 epoch (900 steps, 14,398 examples, 2.6 h, final validation loss 8.7e-5). We planned 2
  epochs, but on this GPU a step takes about 11 s, and the loss had already flattened.

## 4. Feature-engineering benchmark (`training.fe_benchmark`, runs `v1` and `v1-tuned`)

5-fold CV on the train file, then one fit scored on the untouched holdout file. Full tables:
`fe_benchmark/v1/results.md` (HGB + linear, default HGB settings) and `fe_benchmark/v1-tuned/results.md`
(HGB tuned with Optuna, 30 trials per dataset × variant).

Holdout results, HGB tuned:

| dataset | metric | minimal | clean | standard | full |
|---|---|---|---|---|---|
| churn | ROC-AUC | 0.735 | 0.735 | 0.737 | 0.736 |
| transactions | ROC-AUC | 0.540 | 0.532 | 0.663 | **0.665** |
| housing | R² | 0.160 | **0.442** | 0.171 | 0.171 |

- **Transactions:** feature engineering clearly helps. The holdout ROC-AUC rises from 0.54 to 0.66.
- **Churn:** feature engineering makes no difference (all variants are within 0.003).
- **Housing: open problem.** The `minimal`, `standard` and `full` variants reach CV R² 0.84-0.90 but only 0.16-0.17
  on the holdout file, while `clean` scores 0.50 in CV and generalizes to 0.44. A gap this large between CV and holdout
  means one of these features does not carry over from the train file to the holdout file. Likely causes are a
  leaking or ID-like column, or a distribution shift between the two generated files. The cause is not yet
  identified. The next step is to compare per-feature importance and per-column distributions between
  `housing_train` and `housing_holdout`.
- Tuning the HGB model changes the holdout scores by less than 0.01 everywhere.

## 5. Engineering notes (Windows GPU box)

- Gradient checkpointing must stay on. Without it, the 1.5B model's memory use goes past 20 GB, Windows (WDDM)
  spills into shared system memory, and a step slows from 11 s to 95 s.
- The `hf-xet` downloader stalled on this network. Set `HF_HUB_DISABLE_XET=1` to fall back to plain HTTPS
  (~10 MB/s).
- SB3 picks the GPU when `device=auto`. For a 64×64 MLP the CPU is faster, so the pipeline passes `device=cpu`.
- On Windows, stopping a bash wrapper does not stop the Python job it started. Use `pipeline/stop_track.ps1`, which
  kills the whole process tree.

## 6. Reproduce

The pipeline scripts used for these runs are in `training/gpu_pipeline/` (`cpu_track.sh`, `gpu_track.sh`, `chain_day2.sh`). Every
step writes `training/logs/<step>.log`, and every run folder has a `run.json` with the full config, library versions
and GPU name.
