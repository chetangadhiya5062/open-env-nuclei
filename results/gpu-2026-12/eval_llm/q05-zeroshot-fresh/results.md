# LLM agent evaluation: q05-zeroshot-fresh

Base `Qwen/Qwen2.5-0.5B-Instruct` (no adapter); seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.854 ± 0.000 | +0.000 | 86.7% | 260 | 0.0% | 0.0% |
| medium-clean | 0.782 ± 0.090 | -0.065 | 70.0% | 350 | 0.0% | 5.4% |
| hard-clean | 0.653 ± 0.045 | +0.114 | 51.6% | 464 | 0.0% | 0.0% |
