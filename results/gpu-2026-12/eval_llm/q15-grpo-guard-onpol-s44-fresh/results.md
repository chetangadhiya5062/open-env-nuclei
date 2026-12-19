# LLM agent evaluation: q15-grpo-guard-onpol-s44-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-guard-onpol-s44/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.957 ± 0.004 | +0.707 | 1.1% | 0 | 0.0% | 0.0% |
| medium-clean | 0.951 ± 0.003 | +0.762 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.822 ± 0.071 | +0.545 | 4.9% | 1 | 0.0% | 5.9% |
