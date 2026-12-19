# LLM agent evaluation: q15-grpo-ctrl

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-ctrl/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.953 ± 0.013 | +0.676 | 0.0% | 0 |
| medium-clean | 0.936 ± 0.024 | +0.688 | 0.0% | 0 |
| hard-clean | 0.711 ± 0.002 | +0.263 | 2.2% | 0 |
