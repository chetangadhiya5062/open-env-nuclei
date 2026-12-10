# LLM agent evaluation: q15-grpo-preserve-onpol-s43

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-preserve-onpol-s43/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.958 ± 0.011 | +0.715 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.926 ± 0.002 | +0.638 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.714 ± 0.004 | +0.270 | 0.4% | 0 | 0.0% | 0.0% |
