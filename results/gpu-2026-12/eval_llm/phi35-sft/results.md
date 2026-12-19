# LLM agent evaluation: phi35-sft

Base `microsoft/Phi-3.5-mini-instruct`, adapter `training/runs/sft/phi35-sft/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.967 ± 0.005 | +0.774 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.960 ± 0.003 | +0.806 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.968 ± 0.003 | +0.918 | 0.0% | 0 | 0.0% | 0.0% |
