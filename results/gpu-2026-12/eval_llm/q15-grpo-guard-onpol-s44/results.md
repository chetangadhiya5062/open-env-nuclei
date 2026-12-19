# LLM agent evaluation: q15-grpo-guard-onpol-s44

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-guard-onpol-s44/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.957 ± 0.003 | +0.702 | 2.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.952 ± 0.003 | +0.767 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.839 ± 0.084 | +0.590 | 6.1% | 0 | 0.0% | 5.8% |
