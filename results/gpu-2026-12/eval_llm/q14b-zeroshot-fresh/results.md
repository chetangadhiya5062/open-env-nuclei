# LLM agent evaluation: q14b-zeroshot-fresh

Base `Qwen/Qwen2.5-14B-Instruct` (no adapter); seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.944 ± 0.053 | +0.618 | 0.0% | 0 | 0.0% | 2.6% |
| medium-clean | 0.960 ± 0.004 | +0.806 | 1.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.932 ± 0.041 | +0.827 | 0.3% | 1 | 0.7% | 3.8% |
