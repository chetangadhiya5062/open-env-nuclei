# LLM agent evaluation: q7b-zeroshot

Base `Qwen/Qwen2.5-7B-Instruct` (no adapter); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.929 ± 0.066 | +0.516 | 9.6% | 5 |
| medium-clean | 0.923 ± 0.041 | +0.625 | 25.8% | 6 |
| hard-clean | 0.921 ± 0.038 | +0.798 | 26.5% | 12 |
