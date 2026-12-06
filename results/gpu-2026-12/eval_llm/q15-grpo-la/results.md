# LLM agent evaluation: q15-grpo-la

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-la/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.961 ± 0.013 | +0.734 | 0.0% | 0 |
| medium-clean | 0.949 ± 0.016 | +0.749 | 0.0% | 0 |
| hard-clean | 0.728 ± 0.002 | +0.306 | 2.5% | 0 |
