# LLM agent evaluation: q15-grpo-ctrl-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-ctrl/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.950 ± 0.019 | +0.655 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.911 ± 0.019 | +0.564 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.712 ± 0.002 | +0.265 | 2.2% | 0 | 0.0% | 0.0% |
