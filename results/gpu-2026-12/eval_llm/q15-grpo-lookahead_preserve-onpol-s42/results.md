# LLM agent evaluation: q15-grpo-lookahead_preserve-onpol-s42

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-lookahead_preserve-onpol-s42/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.962 ± 0.005 | +0.738 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.957 ± 0.003 | +0.789 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.863 ± 0.040 | +0.651 | 2.7% | 0 | 0.0% | 2.7% |
