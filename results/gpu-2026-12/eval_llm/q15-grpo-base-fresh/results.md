# LLM agent evaluation: q15-grpo-base-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-base/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.954 ± 0.016 | +0.686 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.944 ± 0.016 | +0.727 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.753 ± 0.031 | +0.369 | 5.3% | 0 | 0.5% | 0.7% |
