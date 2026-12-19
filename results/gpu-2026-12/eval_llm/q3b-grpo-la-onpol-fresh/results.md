# LLM agent evaluation: q3b-grpo-la-onpol-fresh

Base `Qwen/Qwen2.5-3B-Instruct`, adapter `training/runs/grpo/q3b-grpo-la-onpol/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.965 ± 0.005 | +0.757 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.957 ± 0.004 | +0.790 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.895 ± 0.061 | +0.733 | 4.0% | 5 | 2.0% | 0.4% |
