# LLM agent evaluation: q15-grpo-la-onpol-s43-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-la-onpol-s43/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.957 ± 0.004 | +0.702 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.950 ± 0.003 | +0.754 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.859 ± 0.050 | +0.640 | 12.1% | 0 | 1.1% | 1.6% |
