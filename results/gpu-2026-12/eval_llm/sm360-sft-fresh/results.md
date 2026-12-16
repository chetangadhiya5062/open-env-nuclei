# LLM agent evaluation: sm360-sft-fresh

Base `HuggingFaceTB/SmolLM2-360M-Instruct`, adapter `training/runs/sft/sm360-sft/adapter`; seeds [900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912, 913, 914, 915, 916, 917, 918, 919]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks | correct cells corrupted | correct cells lost |
|---|---|---|---|---|---|---|
| easy-clean | 0.966 ± 0.005 | +0.769 | 0.0% | 0 | 0.0% | 0.0% |
| medium-clean | 0.960 ± 0.004 | +0.806 | 0.0% | 0 | 0.0% | 0.0% |
| hard-clean | 0.968 ± 0.002 | +0.919 | 0.0% | 0 | 0.0% | 0.0% |
