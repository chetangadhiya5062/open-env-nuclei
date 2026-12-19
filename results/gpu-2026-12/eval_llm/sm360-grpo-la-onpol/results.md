# LLM agent evaluation: sm360-grpo-la-onpol

Base `HuggingFaceTB/SmolLM2-360M-Instruct`, adapter `training/runs/grpo/sm360-grpo-la-onpol/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.854 ± 0.000 | +0.000 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.821 ± 0.000 | +0.127 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.626 ± 0.000 | +0.046 | 0.0% | 0 | 0.0% | 0.0% |
