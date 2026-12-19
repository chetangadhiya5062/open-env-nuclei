# GPU training results (December 2026)

Every number in this file comes from a run on the college GPU workstation. The run that produced each number is
named next to it, and its raw log is in `training/logs/`. Nothing is estimated or copied from elsewhere.

**Machine:** HP Z2 G9, Intel i9-14900 (32 threads), 64 GB RAM, NVIDIA RTX 4000 Ada (20 GB), Windows 11.
**Published adapters (Hugging Face):** [1.5B SFT](https://huggingface.co/chetangadhiya017/qwen2.5-1.5b-data-cleaning-sft), [7B QLoRA SFT](https://huggingface.co/chetangadhiya017/qwen2.5-7b-data-cleaning-qlora-sft), [1.5B GRPO from base](https://huggingface.co/chetangadhiya017/qwen2.5-1.5b-data-cleaning-grpo).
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
| Qwen2.5-1.5B + SFT + GRPO | 0.967 ± 0.005 | 0.960 ± 0.003 | 0.968 ± 0.003 | 0% | `eval_llm/q15-grpo` |
| Qwen2.5-1.5B + SFT + GRPO, temperature 1.3 | 0.967 ± 0.005 | 0.960 ± 0.003 | 0.968 ± 0.003 | 0% | `eval_llm/q15-grpo-t13` |
| Qwen2.5-1.5B + GRPO from base (no SFT, 200 steps) | 0.954 ± 0.018 | 0.939 ± 0.016 | 0.751 ± 0.027 | 0% / 0% / 8.9% | `eval_llm/q15-grpo-base` |
| Qwen2.5-1.5B + GRPO from base (600 steps) | 0.964 ± 0.006 | 0.958 ± 0.003 | 0.714 ± 0.004 | 0% / 0% / 2.9% | `eval_llm/q15-grpo-base-long` |
| **Qwen2.5-1.5B + GRPO v2 from base: lookahead reward (uses the expert) + on-policy states (322 steps, one run, section 1.2)** | **0.964 ± 0.006** | **0.958 ± 0.003** | **0.823 ± 0.022** | 0% / 0% / 10.0% | `eval_llm/q15-grpo-la-onpol` |
| Qwen2.5-7B-Instruct (4-bit), zero-shot | 0.929 ± 0.066 | 0.923 ± 0.041 | 0.921 ± 0.038 | 9.6% / 25.8% / 26.5% | `eval_llm/q7b-zeroshot` |
| Qwen2.5-7B (4-bit) + QLoRA SFT (300 steps) | 0.967 ± 0.005 | 0.960 ± 0.003 | 0.968 ± 0.003 | 0% | `eval_llm/q7b-sft` |
| Qwen2.5-7B (4-bit) + SFT + GRPO | 0.967 ± 0.005 | 0.960 ± 0.003 | 0.968 ± 0.003 | 0% | `eval_llm/q7b-grpo` |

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
4. **GRPO after SFT learned nothing, and the logs show why.** On 34 of the 36 logged steps, `frac_reward_zero_std`
   was 1: all 8 replies sampled for a prompt were identical (policy entropy about 0.0007, KL to the reference model
   about 3e-7). With identical replies the group-relative advantage is zero, so the gradient is zero. The SFT model is
   so sure of the expert action that sampling at temperature 0.9 no longer explores. The GRPO adapter therefore
   scores the same as the SFT adapter. The same happened for 7B (`frac_reward_zero_std` = 1 on 18 of 20 logged
   steps). Raising the sampling temperature to 1.3 did not help: 19 of 39 logged steps were still at 1, and most
   others at 0.9-0.95. The test scores are unchanged.
5. **RL alone gets close to the expert on easy and medium, but not on hard.** GRPO directly on the base 1.5B model, with a fresh LoRA
   (r 16, learning rate 2e-5, temperature 1.0, 800 prompts = 200 steps, 1.9 h), never sees an expert action. It
   learns only from the environment's step reward. The logged batch reward rose from -0.13 to 0.64. On the test
   seeds it moves from the zero-shot model (0.876 / 0.894 / 0.669, 30-74% invalid) to 0.954 / 0.939 / 0.751 with
   almost no invalid actions. It is still short of the expert, most clearly on hard-clean. Here the zero-shot
   model's replies vary enough that most groups have a non-zero reward spread. The share of zero-spread groups was
   0.8-0.95 on most steps instead of 1.
   A 3× longer run (600 steps, 2,400 prompts, 6.6 h, same settings) brings easy and medium to within 0.003 of the
   expert (0.964 / 0.958). Hard-clean, however, drops from 0.751 to 0.714. The batch reward, averaged over blocks of
   100 steps, goes 0.28 → 0.58 → 0.58 → 0.58 → 0.61 → 0.61, so it plateaus after about 200 steps. After that the
   policy itself becomes near-deterministic: 76 of 120 logged steps have `frac_reward_zero_std` = 1. This is the same
   failure that stopped GRPO after SFT. So more steps alone do not close the hard-task gap. Promising next steps are
   an entropy bonus or a larger number of generations per prompt, a dynamic-sampling filter that drops zero-spread
   groups, and per-task curricula that over-sample hard-clean states.
6. **Model size matters zero-shot, not after SFT.** The 7B model (4-bit) is much better than 1.5B zero-shot,
   especially on hard-clean (0.921 vs 0.669). After SFT both sizes reach the expert. 7B needed only 300 SFT steps
   (2.3 h, final validation loss 1.7e-4, with the 1.5B search's hyper-parameters reused). 1.5B was trained for 900
   steps.

### 1.1 Why GRPO-from-base fails on hard-clean

Episode statistics on the hard-clean test seeds show the failure mode directly. The SFT agent finishes in 15 steps
with an episode reward of 5.44. The 200-step GRPO agent needs 28 steps on average (2.5 invalid actions, reward
1.16). The 600-step agent never calls `finish`: every episode runs into the 45-step budget, with reward -0.66.
`python -m training.analysis.trace_episode` prints one such episode (600-step adapter, hard seed 0). After four
sensible actions (`drop_duplicates`, `fix_dates`, `fill_missing age`, `cast_type age`) the policy alternates between
`fill_missing name constant "Kiran Taylor"` and `fill_missing city constant "New York"` for the remaining 40
steps. Both are no-ops after the first time. The fixes that are still needed (for example category standardisation)
are never tried.

Two properties of the training setup are the likely causes.

1. **The one-step reward makes stalling look better than finishing.** GRPO scores each sampled action by the
   environment's reward for that single step. From a state whose observable quality is Q < 1, `finish` earns
   -0.02 - 2(1 - Q), while a no-op earns -0.07. For any Q below 0.975, the no-op wins. The rule-based expert always
   reaches Q = 1 before finishing (checked on 20 seeds per task: Q = 1.000 every time, finish reward +0.98), so the
   prompts drawn from its trajectories never teach what to do in a state the expert would not be in.
2. **The prompts never contain the policy's own mistakes.** All GRPO prompts are states on the expert's trajectory
   (sometimes after a few random actions). Once the learned policy deviates, for example by filling a column with a
   constant instead of the mode, it is in states it was never trained on, and the loop above is the result.

### 1.2 GRPO v2 on hard-clean: ablation and second round

Two fixes, each tested alone and together (`pipeline/chain_day5.sh`; all GRPO from the base 1.5B model with
β = 0, clip-higher ε_high = 0.28, learning rate 2e-5, temperature 1.0, about 300 steps):

- **Lookahead reward** (`reward.kind=lookahead`, `training.rewards.lookahead_action`): the step reward of the
  sampled action plus the return of the rule-based expert continuing from the resulting state. This is a Monte Carlo
  estimate of Q^expert(s, a). **Runs with this reward are not expert-free:** the hand-written expert is part of the
  training signal, although the model never sees its actions as targets. Cost: about 0.14 s per completion on CPU.
- **On-policy states** (`training.collect_onpolicy`, `data.extra_train`): the 200- and 600-step GRPO policies are
  run greedily on GRPO-split seeds (hard 1100-1149, medium 1100-1109), and up to 12 visited states per episode are
  added to the prompt set. This is the state-distribution correction of DAgger, applied to GRPO prompts.

Test seeds 0-9, greedy decoding. Hard-clean episode statistics are means over the 10 hard seeds; "hit budget"
counts episodes that ran into the 45-step limit instead of calling `finish`.

| run | reward | prompts | easy | medium | hard | hard: steps / episode reward / hit budget |
|---|---|---|---|---|---|---|
| q15-grpo-base (earlier, 200 steps) | step | 800 expert-trajectory | 0.954 | 0.939 | 0.751 ± 0.027 | 28.0 / 1.16 / 3 of 10 |
| q15-grpo-base-long (earlier, 600 steps) | step | 2,400 expert-trajectory | 0.964 | 0.958 | 0.714 ± 0.004 | 45.0 / -0.66 / 10 of 10 |
| q15-grpo-onpol | step | 600 + 690 on-policy | 0.957 | 0.952 | 0.683 ± 0.052 | 44.1 / -3.70 / 9 of 10 |
| q15-grpo-la | lookahead | 1,200 expert-trajectory | 0.961 | 0.949 | 0.728 ± 0.002 | 40.0 / 0.25 / 8 of 10 |
| **q15-grpo-la-onpol** | **lookahead** | **600 + 690 on-policy** | **0.964** | **0.958** | **0.823 ± 0.022** | **22.0 / 2.52 / 0 of 10** |
| q15-grpo-la-onpol-s43 (repeat, training seed 43) | lookahead | 600 + 690 on-policy | 0.957 | 0.952 | 0.890 ± 0.052 | 45.0 / - / 10 of 10 |
| q15-grpo-la-onpol-s44 (repeat, training seed 44) | lookahead | 600 + 690 on-policy | 0.964 | 0.958 | 0.837 ± 0.032 | 43.3 / - / 7 of 10 |
| q15-grpo-ctrl (matched control) | step | 1,200 expert-trajectory | 0.953 | 0.936 | 0.711 ± 0.002 | 45.0 / - / 10 of 10 |
| q15-grpo-r2-cont (round 2, continues q15-grpo-la-onpol) | lookahead | 300 + 1,150 on-policy | 0.964 | 0.958 | 0.834 ± 0.033 | 45.0 / 0.88 / 10 of 10 |
| q15-grpo-r2-base (round 2, from base) | lookahead | 300 + 1,150 on-policy | 0.793 | 0.723 | 0.785 ± 0.024 | 45.0 / 1.07 / 10 of 10 |
| SFT on expert demonstrations | - | - | 0.967 | 0.960 | 0.968 ± 0.003 | 15.0 / 5.44 / 0 of 10 |

Each run took 2.8-3.0 h for about 300-320 steps on the RTX 4000 Ada, plus 5-10 min of evaluation.

Round 2 adds 460 states visited by `q15-grpo-la-onpol` (hard seeds 1150-1199, medium 1110-1119) to the 690
round-1 states (`pipeline/chain_day6.sh`, 3.6-3.8 h per run). The ± values are the spread over test seeds, not over
training runs. Every row is **one training run**. Round 2 continues the seed-42 model.

**Findings.**

1. **Lookahead plus on-policy states helps on hard-clean, and the gain repeats.** Three training seeds give 0.823,
   0.890 and 0.837 (mean 0.850), against 0.711 for the control with the same β, clip and learning rate. Each change
   alone (0.728 and 0.683) is close to the control, which favours an interaction, but the control and the two
   single-change cells are one run each. Finishing does not repeat: only seed 42 ended every hard episode itself.
2. **A second round did not clearly help.** Continuing the round-1 model gives 0.834, a gain of 0.011 that is within
   the spread over test seeds, and the looping is back: all 10 hard episodes hit the 45-step budget. Training from
   the base model on the same states gives 0.785 on hard-clean and falls *below do-nothing* on easy (0.793 vs 0.854)
   and medium (0.723 vs 0.795).
3. **The lookahead reward does not teach `finish` on an unclean table.** The expert would repair whatever is left, so
   nearly any valid action scores higher than finishing early. The round-1 model's `finish` calls at Q ≈ 0.9 were
   premature (step reward -0.23 on hard seed 0). They shortened the episodes, but the reward did not ask for them,
   and round 2 removed them. The reward also barely separates a useful fix from a no-op (a 0.07 gap), because the
   expert makes the fix later anyway.
4. **The environment reward has a loophole: corrupting valid data is cheaper than doing nothing.** A no-op costs
   0.07. Overwriting correct values with other allowed values costs only 0.02, because the table changes and the
   observable quality does not drop. The from-base round-2 model does this on easy seed 0: it maps plans `basic` and
   `enterprise` to `pro`, and all cities to `New York`. The hidden grader punishes it, the reward does not. Closing
   this loophole (for example a penalty for changing cells that had no issue) should come before more GRPO runs on
   this reward.
5. **Invalid actions are not a new cost.** The round-1 model has 10.0% on hard-clean, the 200-step baseline 8.9%. In
   the three episodes traced, most rejections were `fill_missing` on a numeric column before `cast_type`.

### 1.3 Closing the loophole: the guarded reward

`reward.kind=guarded` (`training/guarded_reward.py`) adds two guards to the step reward. Changing the meaning of a
cell whose value is recoverable costs as much as fixing a cell earns. Repeating an action that already did nothing
costs 0.5. Neither guard uses the expert or the hidden clean table. On the expert's own actions (one seed per task)
the guarded reward equals the step reward exactly.

`python -m training.analysis.reward_fidelity` checks each reward against the hidden grader on 150 GRPO states and a
fixed, hand-written list of candidate actions, which deliberately includes corrupting ones:

| reward | harmful actions scored above a no-op | helpful actions scored no better than a no-op | states whose top-scored action is harmful |
|---|---|---|---|
| step | 704 of 1,004 (70%) | 0 of 876 | 16 of 150 |
| lookahead | 989 of 1,004 (99%) | 15 of 876 (2%) | 16 of 150 |
| **guarded** | **2 of 1,004 (0.2%)** | 45 of 876 (5%) | **0 of 150** |

So the lookahead reward made the loophole worse, not better. The price of the guards is that 5% of the helpful
actions, those that repair some cells and damage others, no longer pay. Whether this gives better agents is tested in
`pipeline/chain_day8.sh` (three training seeds). Because seeds 0-9 have now been looked at after many GRPO
experiments, the main models are also scored on fresh seeds 900-919, which no LLM run has used.

**First training result: worse on hard-clean.** Guarded reward plus on-policy states, training seed 42, scores 0.962 /
0.955 / 0.643, below the matched control's 0.711 on hard. In one traced hard episode the agent cycles through no-ops
and twice calls `drop_rows_with_missing`, although the reward charges more than 2 points for it. A possible cause is
the stall guard: it makes any *untried* action the best choice in a stuck state, and dropping rows is a harmless
no-op in many training states. Agreeing with the grader action by action is therefore not enough to train a better
agent. `pipeline/chain_day9.sh` tests the preservation guard alone (`preserve`) and combined with the lookahead reward
(`lookahead_preserve`, 0 of 1,004 harmful actions above a no-op, 60 of 876 helpful ones not paid).

**All three training seeds** (guarded reward + on-policy states; test seeds 0-9). "Corrupted" and "lost" are the share
of initially correct cells whose meaning changed or whose row was deleted (the rule-based expert: 0% for both).

| training seed | easy | medium | hard | hard: corrupted | hard: lost |
|---|---|---|---|---|---|
| 42 | 0.962 | 0.955 | 0.643 ± 0.041 | not measured | not measured |
| 43 | 0.842 | 0.770 | 0.722 ± 0.061 | 0.0% | 11.8% |
| 44 | 0.957 | 0.952 | 0.839 ± 0.084 | 0.0% | 5.8% |

The hard-clean mean is 0.735, below lookahead + on-policy states (0.850) and near the control (0.711), with a large
spread between seeds. The guard does what it was built for, since almost no valid value is overwritten, but these
agents delete rows instead. This is not a loophole: replaying every `drop_rows_with_missing` action of seeds 43 and 44
gives no positive reward, and -2.5 to -4 when it costs rows on medium and hard. It happens only after five or more
steps, so the policy fails in late states rather than exploiting the reward.

**Preservation guard + lookahead + on-policy states, first run** (training seed 42, test seeds 0-9): 0.962 / 0.957 /
0.863 ± 0.040, against 0.823 for the same seed without the guard. On hard-clean 0.0% of correct cells were corrupted
and 2.7% lost, and 8 of 10 episodes hit the step budget. One run, within the range of the three runs without the guard
(0.823-0.890). All five planned runs are now finished; see 1.5.

### 1.4 Fresh test seeds (900-919)

Twenty environment seeds per task that no LLM run had used for training, selection or testing. Scores are means over
the seeds; "corrupted / lost" is the share of initially correct cells on hard-clean.

| model (1.5B) | training seed | easy | medium | hard | hard: corrupted / lost |
|---|---|---|---|---|---|
| SFT on expert demonstrations | 42 | 0.966 | 0.960 | 0.968 ± 0.002 | 0.0% / 0.0% |
| **GRPO, lookahead + on-policy states** | 42 | 0.964 | 0.957 | 0.831 ± 0.016 | 0.0% / 0.3% |
| | 43 | 0.957 | 0.950 | 0.859 ± 0.050 | 1.1% / 1.6% |
| | 44 | 0.964 | 0.957 | 0.846 ± 0.031 | 0.0% / 0.0% |
| GRPO, guarded + on-policy states | 42 | 0.962 | 0.952 | 0.662 ± 0.050 | 0.0% / 11.9% |
| | 43 | 0.751 | 0.811 | 0.714 ± 0.056 | 0.7% / 11.6% |
| | 44 | 0.957 | 0.951 | 0.822 ± 0.071 | 0.0% / 5.9% |
| GRPO, guarded | 42 | 0.964 | 0.957 | 0.730 ± 0.005 | 0.0% / 0.0% |
| GRPO, step reward (matched control) | 42 | 0.950 | 0.911 | 0.712 ± 0.002 | 0.0% / 0.0% |
| GRPO, step reward (200 steps, β 0.02) | 42 | 0.954 | 0.944 | 0.753 ± 0.031 | 0.5% / 0.7% |

The lookahead + on-policy result carries over: 0.845 on average over three training seeds, against 0.850 on seeds 0-9,
and every one of its runs beats every single-run step-reward model. The guarded reward averages 0.733 with on-policy
states and 0.730 without, about the same as the control. Rows are deleted in quantity only when it is combined with
on-policy states.

### 1.5 Preservation guard: all runs, and the first small-model results

**Preservation guard** (hard-clean, mean over training seeds; "corrupted / lost" on fresh seeds):

| GRPO recipe (1.5B, from base) | runs | seeds 0-9 | fresh 900-919 | fresh: corrupted / lost |
|---|---|---|---|---|
| lookahead + on-policy states (round 1) | 3 | 0.850 | 0.845 | 0.0-1.1% / 0.0-1.6% |
| lookahead + preservation guard + on-policy states | 3 | 0.843 (0.863, 0.856, 0.811) | 0.832 (0.839, 0.850, 0.807) | 0.0% / 1.6-4.7% |
| preservation guard + on-policy states (no lookahead) | 2 | 0.739 (0.764, 0.714) | 0.746 (0.788, 0.703) | 0.0% / 0.0-2.5% |
| step reward (matched control) | 1 | 0.711 | 0.712 | 0.0% / 0.0% |

The guard does what it was built for: no run trained with it corrupted a single correct cell. It does not raise the
score: with the lookahead reward it is within noise of round 1, and on its own it is about the control. Some rows
are still deleted (up to 4.7% of correct cells lost). Fresh-seed damage for older runs: the second-round model trained
from base corrupts 27.9% of correct cells on fresh hard-clean tables (0.759), and the on-policy-only model loses 15.4%.

**Size and family ladder (hard-clean, seeds 0-9 / fresh 900-919).** SFT = expert demonstrations; GRPO = round-1
recipe from the base model. One training run per cell except 1.5B GRPO (3 runs).

| model | untrained | SFT | GRPO round-1 recipe |
|---|---|---|---|
| SmolLM2-360M | 0.626 / 0.626 | 0.965 / 0.968 | 0.626 / 0.626 |
| Qwen2.5-0.5B | 0.637 / 0.653 | 0.968 / 0.968 | 0.680 / 0.680 |
| Qwen2.5-1.5B | 0.669 / 0.651 | 0.968 / 0.968 | 0.850 / 0.845 (3 runs) |
| SmolLM2-1.7B | 0.608 / 0.609 | 0.968 / 0.968 | 0.611 / 0.611 |
| Qwen2.5-3B | 0.837 / 0.797 | 0.968 / 0.968 | 0.896 / 0.895 |
| Phi-3.5-mini (3.8B) | 0.876 / 0.860 | 0.968 / 0.968 | not planned yet |
| Qwen2.5-7B (4-bit) | 0.921 / 0.929 | 0.968 / 0.968 | 0.770 / 0.794 |
| Qwen2.5-14B (4-bit) | 0.950 / 0.932 | 0.968 / 0.968 | stopped at step 62 of 322, not scored |
| Qwen2.5-32B (4-bit) | 0.962 / 0.965 | needs the 48 GB GPU | needs the 48 GB GPU |

- **SFT reaches the expert at every size finished so far, in all three families**, from 360M up, with no damaged cells in
  the runs where damage was measured. The benchmark does not separate these models after SFT.
- **The RL recipe does not transfer to SmolLM2.** On hard-clean it adds nothing at 360M and 0.003 at 1.7B, although
  SmolLM2-1.7B is larger than the Qwen model that gains 0.18-0.19. So size alone does not explain when RL works. A
  possible reason, not tested, is that RL needs an untrained model that already finds useful actions sometimes:
  untrained SmolLM2-1.7B makes 95-97% invalid actions on hard-clean, and SmolLM2-360M scores the same on every seed.
- **Qwen2.5-3B gives the best RL-from-base score so far** (0.896 / 0.895), but it corrupts 4.4% / 2.0% of correct
  cells on hard-clean, where its SFT version corrupts none. It was trained without the preservation guard.
- **The same recipe makes 7B worse** (one run): 0.921 / 0.929 untrained falls to 0.770 / 0.794 on hard-clean, and
  medium-clean ends at 0.932 / 0.938. It corrupts and loses no correct cells, so the loss is unfinished cleaning, not
  damage. The cause has not been checked. Across sizes the recipe helps at 0.5B-3B and hurts at 7B.
- **Untrained models improve with size and 32B almost reaches the expert** (0.962 / 0.965, no corrupted cells, at most
  0.7% of correct cells lost). Fine-tuning has almost no room left there, so harder tasks are needed to learn
  anything from 32B training.
- **14B GRPO did not fit in 20 GB.** It took about 44 minutes per step and was stopped; it moves to the 48 GB GPU.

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
- **Housing:** the `minimal`, `standard` and `full` variants reach CV R² 0.84-0.90 but only 0.16-0.17 on the
  holdout file. See section 4.1: the cause was a bug in the data generator, now fixed.
- Tuning the HGB model changes the holdout scores by less than 0.01 everywhere.

### 4.1 Bug found: train and holdout files came from different "worlds"

In `featureforge/samples.py`, the housing neighbourhood price effects, the transactions merchant popularity and the
set of risky merchants were all drawn from the row seed. The train file (seed 103 / 105) and the holdout file
(seed 204 / 206) therefore had different rules. Measured on the v1 files, the per-neighbourhood mean log-price in
train vs holdout has correlation **-0.10** across the 40 neighbourhoods. A model that learns the neighbourhood is
right in CV and wrong on holdout by construction. Churn has no such per-seed effects, and it showed no gap.

Fix (commit "fix(samples): share category effects…"): these effects are now drawn from a fixed `WORLD_SEED`, and
`tests/test_samples_world.py` guards against a regression. With the fixed files the correlation is **0.99**. The
v1 numbers above were measured on the old files. The re-run on the fixed files (`fe_benchmark/v2`, data in
`training/runs/tabular_v2`, same seeds and settings, HGB):

| dataset | metric | minimal | clean | standard | full |
|---|---|---|---|---|---|
| churn | holdout ROC-AUC | 0.730 | 0.732 | 0.734 | 0.732 |
| housing | CV R² | 0.838 | 0.498 | 0.897 | 0.898 |
| housing | holdout R² | 0.839 | 0.498 | **0.894** | 0.893 |
| transactions | holdout ROC-AUC | 0.558 | 0.549 | **0.667** | 0.666 |

- The housing CV vs holdout gap is gone: CV and holdout now agree to within 0.005 R².
- With trustworthy holdout numbers, feature engineering clearly pays off on housing (R² 0.84 → 0.89) and on
  transactions (ROC-AUC 0.56 → 0.67). It does not on churn.
- `clean` loses most of the housing signal (R² 0.50). That variant ends up with only 7 features. The likely
  reason, not yet checked, is that it drops or fails to encode `neighborhood`. This is worth a separate look in
  FeatureForge's cleaning step.
- With Optuna-tuned HGB (`fe_benchmark/v2-tuned`), the holdout numbers for minimal → full are: churn ROC-AUC
  0.735 → 0.736, housing R² 0.840 → 0.894 (standard), and transactions ROC-AUC 0.573 → 0.681. Tuning adds at most
  0.015 on top of the default model.

### 4.2 Bug found: the `clean` variant silently dropped every categorical column

In the v2 results, `clean` scored far below even `minimal` on housing (hold-out R² 0.50 vs 0.84 with gradient
boosting). The cause was in the benchmark, not in FeatureForge. `auto_recipe(level="clean")` does no encoding, and
the benchmark's `to_xy` keeps only numeric columns, so categorical features such as housing's neighbourhood were
dropped without a warning. The benchmark now appends an `ordinal_encode` step to the `clean` recipe, the same
encoding `minimal` uses (run `v3`, untuned, repo datasets, 19 min on CPU).

| dataset | metric (hold-out, hgb) | `clean` v2 | `clean` v3 (fixed) | `minimal` v3 | `standard` v3 |
|---|---|---|---|---|---|
| churn | ROC-AUC | 0.732 | 0.733 | 0.730 | 0.734 |
| housing | R² | 0.498 | 0.842 | 0.839 | 0.894 |
| transactions | ROC-AUC | 0.549 | 0.565 | 0.558 | 0.667 |

With the fix the ordering is what one would expect: cleaning alone is on par with or slightly above the minimal
baseline, and the real gains come from feature engineering (`standard`: +0.05 R² on housing, +0.10 ROC-AUC on
transactions).

## 5. Engineering notes (Windows GPU box)

- Gradient checkpointing must stay on. Without it, the 1.5B model's memory use goes past 20 GB, Windows (WDDM)
  spills into shared system memory, and a step slows from 11 s to 95 s.
- The `hf-xet` downloader stalled on this network. Set `HF_HUB_DISABLE_XET=1` to fall back to plain HTTPS
  (~10 MB/s).
- SB3 picks the GPU when `device=auto`. For a 64×64 MLP the CPU is faster, so the pipeline passes `device=cpu`.
- On Windows, stopping a bash wrapper does not stop the Python job it started. Use `training/gpu_pipeline/history/stop_track.ps1`, which
  kills the whole process tree.

## 6. Reproduce

The scripts that produced these runs are kept in `training/gpu_pipeline/history/` (they use this box's fixed paths).
To continue on another machine use `training/RESUME.md` and `training/gpu_pipeline/next_runs.sh`. Every
step writes `training/logs/<step>.log`, and every run folder has a `run.json` with the full config, library versions
and GPU name.
