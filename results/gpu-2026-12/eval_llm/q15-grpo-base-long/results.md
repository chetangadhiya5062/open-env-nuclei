# LLM agent evaluation: q15-grpo-base-long

Base `Qwen/Qwen2.5-1.5B-Instruct`, adapter `training/runs/grpo/q15-grpo-base-long/adapter`; seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]; greedy decoding.

| task | score (mean ± std) | improvement | invalid-action rate | fallbacks |
|---|---|---|---|---|
| easy-clean | 0.964 ± 0.006 | +0.755 | 0.0% | 0 |
| medium-clean | 0.958 ± 0.003 | +0.795 | 0.0% | 0 |
| hard-clean | 0.714 ± 0.004 | +0.269 | 2.9% | 2 |
