# LLM agent evaluation: q15-grpo-guard-onpol-s42

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-guard-onpol-s42/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.962 ± 0.005 | +0.738 | 0.0% | 0 |
| medium-clean | 0.955 ± 0.004 | +0.781 | 0.0% | 0 |
| hard-clean | 0.643 ± 0.041 | +0.088 | 5.9% | 1 |
