# LLM agent evaluation: q15-grpo-preserve-onpol-s43-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-preserve-onpol-s43/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.955 ± 0.014 | +0.689 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.925 ± 0.003 | +0.633 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.703 ± 0.027 | +0.243 | 0.8% | 0 | 0.0% | 0.0% |
