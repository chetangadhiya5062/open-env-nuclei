# LLM agent evaluation: sm17-grpo-la-onpol

Base `HuggingFaceTB/SmolLM2-1.7B-Instruct`, adapter `training/runs/grpo/sm17-grpo-la-onpol/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.943 ± 0.021 | +0.609 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.903 ± 0.028 | +0.528 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.611 ± 0.001 | +0.006 | 1.1% | 0 | 0.0% | 0.0% |
