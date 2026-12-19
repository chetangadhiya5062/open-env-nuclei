# LLM agent evaluation: sm17-grpo-la-onpol-fresh

Base `HuggingFaceTB/SmolLM2-1.7B-Instruct`, adapter `training/runs/grpo/sm17-grpo-la-onpol/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.944 ± 0.019 | +0.617 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.894 ± 0.023 | +0.481 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.611 ± 0.001 | +0.007 | 5.8% | 0 | 0.0% | 0.0% |
