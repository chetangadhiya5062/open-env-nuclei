# LLM agent evaluation: q7b-grpo-la-onpol

Base `Qwen/Qwen2.5-7B-Instruct`, adapter `training/runs/grpo/q7b-grpo-la-onpol/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.964 ± 0.006 | +0.755 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.932 ± 0.003 | +0.667 | 1.1% | 0 | 0.0% | 0.0% |
| hard-clean | 0.770 ± 0.096 | +0.414 | 5.5% | 7 | 0.0% | 0.0% |
