# LLM agent evaluation: q15-grpo-lookahead_preserve-onpol-s44

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-lookahead_preserve-onpol-s44/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.907 ± 0.017 | +0.361 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.924 ± 0.003 | +0.630 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.811 ± 0.024 | +0.518 | 6.2% | 6 | 0.0% | 2.6% |
