# LLM agent evaluation: q3b-grpo-la-onpol

Base `Qwen/Qwen2.5-3B-Instruct`, adapter `training/runs/grpo/q3b-grpo-la-onpol/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.964 ± 0.006 | +0.755 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.959 ± 0.003 | +0.798 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.896 ± 0.055 | +0.735 | 10.3% | 24 | 4.4% | 0.0% |
