# LLM agent evaluation: phi35-zeroshot-fresh

Base `microsoft/Phi-3.5-mini-instruct` (no adapter); seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.961 ± 0.009 | +0.730 | 28.8% | 64 | 0.8% | 0.0% |
| medium-clean | 0.944 ± 0.020 | +0.726 | 24.4% | 83 | 2.0% | 0.0% |
| hard-clean | 0.860 ± 0.057 | +0.643 | 46.6% | 214 | 0.7% | 0.0% |
