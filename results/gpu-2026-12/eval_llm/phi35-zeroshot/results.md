# LLM agent evaluation: phi35-zeroshot

Base `microsoft/Phi-3.5-mini-instruct` (no adapter); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.958 ± 0.016 | +0.711 | 34.8% | 40 | 0.0% | 0.0% |
| medium-clean | 0.952 ± 0.011 | +0.767 | 28.3% | 52 | 1.2% | 0.0% |
| hard-clean | 0.876 ± 0.056 | +0.684 | 43.6% | 113 | 1.7% | 0.0% |
