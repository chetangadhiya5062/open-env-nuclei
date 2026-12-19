# LLM agent evaluation: q15-grpo-guard-onpol-s43-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-guard-onpol-s43/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.751 ± 0.105 | -0.707 | 4.0% | 0 | 0.7% | 20.3% |
| medium-clean | 0.811 ± 0.073 | +0.077 | 22.0% | 0 | 0.6% | 5.9% |
| hard-clean | 0.714 ± 0.056 | +0.270 | 28.3% | 0 | 0.7% | 11.6% |
