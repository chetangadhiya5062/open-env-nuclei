# LLM agent evaluation: q05-grpo-la-onpol-fresh

Base `Qwen/Qwen2.5-0.5B-Instruct`, adapter `training/runs/grpo/q05-grpo-la-onpol/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.854 ± 0.000 | +0.000 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.795 ± 0.000 | +0.000 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.680 ± 0.000 | +0.182 | 0.0% | 0 | 0.0% | 0.0% |
