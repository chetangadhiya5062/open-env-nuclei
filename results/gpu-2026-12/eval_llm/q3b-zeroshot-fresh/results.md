# LLM agent evaluation: q3b-zeroshot-fresh

Base `Qwen/Qwen2.5-3B-Instruct` (no adapter); seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.958 ± 0.022 | +0.711 | 11.3% | 0 | 1.6% | 0.0% |
| medium-clean | 0.944 ± 0.029 | +0.726 | 22.3% | 1 | 1.5% | 0.0% |
| hard-clean | 0.797 ± 0.104 | +0.482 | 3.4% | 0 | 0.0% | 0.0% |
