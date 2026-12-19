# LLM agent evaluation: q15-grpo-onpol

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-onpol/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.957 ± 0.004 | +0.707 | 0.0% | 0 |
| medium-clean | 0.952 ± 0.002 | +0.764 | 0.0% | 0 |
| hard-clean | 0.683 ± 0.052 | +0.191 | 2.3% | 5 |
