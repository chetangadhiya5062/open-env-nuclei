# LLM agent evaluation: q05-zeroshot

Base `Qwen/Qwen2.5-0.5B-Instruct` (no adapter); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.854 ± 0.000 | +0.000 | 100.0% | 150 | 0.0% | 0.0% |
| medium-clean | 0.806 ± 0.013 | +0.051 | 63.6% | 159 | 0.0% | 0.0% |
| hard-clean | 0.637 ± 0.040 | +0.073 | 70.4% | 317 | 0.0% | 0.0% |
