# LLM agent evaluation: q15-grpo-r2-base

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-r2-base/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.793 ± 0.039 | -0.420 | 3.3% | 0 |
| medium-clean | 0.723 ± 0.015 | -0.353 | 0.0% | 0 |
| hard-clean | 0.785 ± 0.024 | +0.452 | 0.2% | 0 |
