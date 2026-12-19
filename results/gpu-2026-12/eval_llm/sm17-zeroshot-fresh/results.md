# LLM agent evaluation: sm17-zeroshot-fresh

Base `HuggingFaceTB/SmolLM2-1.7B-Instruct` (no adapter); seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.908 ± 0.029 | +0.367 | 5.0% | 15 | 0.0% | 0.0% |
| medium-clean | 0.892 ± 0.044 | +0.471 | 2.2% | 11 | 0.0% | 0.0% |
| hard-clean | 0.609 ± 0.004 | +0.003 | 97.2% | 319 | 0.0% | 0.0% |
