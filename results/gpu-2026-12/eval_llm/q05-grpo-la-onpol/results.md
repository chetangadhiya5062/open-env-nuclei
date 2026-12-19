# LLM agent evaluation: q05-grpo-la-onpol

Base `Qwen/Qwen2.5-0.5B-Instruct`, adapter `training/runs/grpo/q05-grpo-la-onpol/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.854 ± 0.000 | +0.000 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.795 ± 0.000 | +0.000 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.680 ± 0.000 | +0.182 | 0.0% | 0 | 0.0% | 0.0% |
