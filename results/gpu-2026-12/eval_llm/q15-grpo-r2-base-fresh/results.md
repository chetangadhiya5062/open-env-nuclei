# LLM agent evaluation: q15-grpo-r2-base-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-r2-base/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.797 ± 0.030 | -0.393 | 2.0% | 0 | 26.6% | 0.0% |
| medium-clean | 0.730 ± 0.020 | -0.318 | 0.2% | 0 | 35.3% | 0.0% |
| hard-clean | 0.759 ± 0.026 | +0.385 | 0.0% | 0 | 27.9% | 0.0% |
