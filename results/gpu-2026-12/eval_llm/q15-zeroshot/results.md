# LLM agent evaluation: q15-zeroshot

Base `Qwen/Qwen2.5-1.5B-Instruct` (no adapter); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.876 ± 0.033 | +0.149 | 74.0% | 111 |
| medium-clean | 0.894 ± 0.048 | +0.483 | 30.4% | 75 |
| hard-clean | 0.669 ± 0.056 | +0.156 | 32.7% | 137 |
