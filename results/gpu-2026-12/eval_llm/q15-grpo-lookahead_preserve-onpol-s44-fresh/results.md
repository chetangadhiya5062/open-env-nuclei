# LLM agent evaluation: q15-grpo-lookahead_preserve-onpol-s44-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-lookahead_preserve-onpol-s44/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.901 ± 0.015 | +0.319 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.923 ± 0.004 | +0.622 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.807 ± 0.032 | +0.509 | 6.0% | 12 | 0.0% | 3.0% |
