# LLM agent evaluation: q15-grpo-guard-onpol-s43

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-guard-onpol-s43/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.842 ± 0.094 | -0.083 | 3.3% | 0 | 0.0% | 8.3% |
| medium-clean | 0.770 ± 0.066 | -0.123 | 23.6% | 0 | 0.2% | 11.2% |
| hard-clean | 0.722 ± 0.061 | +0.289 | 30.4% | 0 | 0.0% | 11.8% |
