# LLM agent evaluation: q15-grpo-preserve-onpol-s42-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-preserve-onpol-s42/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.964 ± 0.005 | +0.751 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.957 ± 0.004 | +0.791 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.788 ± 0.043 | +0.458 | 4.9% | 0 | 0.0% | 2.5% |
