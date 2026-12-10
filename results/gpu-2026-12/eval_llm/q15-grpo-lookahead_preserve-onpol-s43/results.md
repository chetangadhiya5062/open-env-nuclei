# LLM agent evaluation: q15-grpo-lookahead_preserve-onpol-s43

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-lookahead_preserve-onpol-s43/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.959 ± 0.004 | +0.716 | 0.7% | 0 | 0.0% | 0.0% |
| medium-clean | 0.953 ± 0.003 | +0.769 | 0.4% | 0 | 0.0% | 0.0% |
| hard-clean | 0.856 ± 0.020 | +0.632 | 3.8% | 0 | 0.0% | 0.7% |
