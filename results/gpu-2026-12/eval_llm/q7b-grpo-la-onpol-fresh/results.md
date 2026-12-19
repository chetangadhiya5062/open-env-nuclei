# LLM agent evaluation: q7b-grpo-la-onpol-fresh

Base `Qwen/Qwen2.5-7B-Instruct`, adapter `training/runs/grpo/q7b-grpo-la-onpol/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.964 ± 0.005 | +0.751 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.938 ± 0.011 | +0.697 | 5.7% | 0 | 0.0% | 0.0% |
| hard-clean | 0.794 ± 0.071 | +0.473 | 9.8% | 1 | 0.0% | 0.0% |
