# LLM agent evaluation: q15-grpo-base

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-base/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.954 ± 0.018 | +0.687 | 0.0% | 0 |
| medium-clean | 0.939 ± 0.016 | +0.702 | 0.0% | 0 |
| hard-clean | 0.751 ± 0.027 | +0.366 | 8.9% | 3 |
