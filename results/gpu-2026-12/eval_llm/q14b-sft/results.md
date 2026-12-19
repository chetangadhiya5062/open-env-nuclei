# LLM agent evaluation: q14b-sft

Base `Qwen/Qwen2.5-14B-Instruct`, adapter `training/runs/sft/q14b-sft/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.967 ± 0.005 | +0.774 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.960 ± 0.003 | +0.806 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.968 ± 0.003 | +0.918 | 0.0% | 0 | 0.0% | 0.0% |
