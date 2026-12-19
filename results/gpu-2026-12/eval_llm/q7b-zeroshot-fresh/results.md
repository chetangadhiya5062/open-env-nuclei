# LLM agent evaluation: q7b-zeroshot-fresh

Base `Qwen/Qwen2.5-7B-Instruct` (no adapter); seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.938 ± 0.057 | +0.573 | 8.4% | 8 | 0.0% | 2.8% |
| medium-clean | 0.910 ± 0.074 | +0.559 | 32.8% | 28 | 0.0% | 3.7% |
| hard-clean | 0.929 ± 0.041 | +0.818 | 15.2% | 34 | 0.4% | 2.2% |
