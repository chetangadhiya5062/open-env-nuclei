# LLM agent evaluation: q15-grpo-onpol-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-onpol/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.958 ± 0.006 | +0.714 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.952 ± 0.003 | +0.763 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.661 ± 0.058 | +0.135 | 4.6% | 14 | 0.0% | 15.4% |
