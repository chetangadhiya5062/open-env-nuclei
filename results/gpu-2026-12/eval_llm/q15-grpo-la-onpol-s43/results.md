# LLM agent evaluation: q15-grpo-la-onpol-s43

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-la-onpol-s43/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.957 ± 0.004 | +0.705 | 0.0% | 0 |
| medium-clean | 0.952 ± 0.003 | +0.764 | 0.0% | 0 |
| hard-clean | 0.890 ± 0.052 | +0.718 | 4.7% | 0 |
