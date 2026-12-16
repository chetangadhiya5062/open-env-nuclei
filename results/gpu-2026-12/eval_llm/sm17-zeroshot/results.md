# LLM agent evaluation: sm17-zeroshot

Base `HuggingFaceTB/SmolLM2-1.7B-Instruct` (no adapter); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.920 ± 0.038 | +0.449 | 4.7% | 7 | 0.0% | 0.0% |
| medium-clean | 0.877 ± 0.045 | +0.399 | 3.6% | 9 | 0.0% | 0.0% |
| hard-clean | 0.608 ± 0.001 | +0.001 | 94.9% | 55 | 0.0% | 0.0% |
