# LLM agent evaluation: q15-zeroshot-fresh

Base `Qwen/Qwen2.5-1.5B-Instruct` (no adapter); seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.887 ± 0.037 | +0.226 | 61.0% | 183 | 0.0% | 0.0% |
| medium-clean | 0.854 ± 0.050 | +0.288 | 68.2% | 341 | 0.0% | 0.0% |
| hard-clean | 0.651 ± 0.054 | +0.108 | 67.1% | 591 | 0.3% | 0.0% |
