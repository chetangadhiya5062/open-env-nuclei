# LLM agent evaluation: q3b-zeroshot

Base `Qwen/Qwen2.5-3B-Instruct` (no adapter); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.958 ± 0.021 | +0.712 | 3.5% | 0 | 1.6% | 0.0% |
| medium-clean | 0.958 ± 0.008 | +0.797 | 13.1% | 0 | 0.4% | 0.0% |
| hard-clean | 0.837 ± 0.120 | +0.585 | 4.2% | 0 | 0.0% | 0.0% |
