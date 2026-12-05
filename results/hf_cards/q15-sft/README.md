---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - sft
  - trl
  - data-cleaning
  - openenv
  - agent
---

# Qwen2.5-1.5B data-cleaning agent (LoRA, SFT)

A LoRA adapter for [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). It turns the
model into the agent for the data-cleaning environment in
[open-env-nuclei](https://github.com/chetangadhiya5062/open-env-nuclei). At each step, the model reads a description
of a messy table and replies with one JSON cleaning action (for example `fill_missing`, `drop_duplicates` or
`cast_type`). The environment applies the action and scores the result.

## Results (test seeds 0-9, never used in training or model selection)

Environment grader score, mean ± std over 10 seeds, greedy decoding:

| agent | easy-clean | medium-clean | hard-clean | invalid actions |
|---|---|---|---|---|
| do-nothing | 0.854 | 0.795 | 0.608 | 0% |
| Qwen2.5-1.5B-Instruct, zero-shot | 0.876 ± 0.033 | 0.894 ± 0.048 | 0.669 ± 0.056 | 30-74% |
| **this adapter** | **0.967 ± 0.005** | **0.960 ± 0.003** | **0.968 ± 0.003** | **0%** |
| rule-based expert (teacher) | 0.967 ± 0.006 | 0.960 ± 0.004 | 0.968 ± 0.003 | 0% |

The adapter matches the hand-written expert it was trained to imitate. It does not beat that expert: the
demonstrations come from it, and the current tasks are already solved at the expert's level.

## Training

- Data: 14,398 (prompt, expert action) pairs from environment seeds 100-699. The prompt is exactly what the agent
  sends at inference, and the loss is computed on the completion only.
- LoRA: r 16, alpha 16, dropout 0.014, all linear layers. These were chosen by an 8-trial Optuna search on
  validation loss (validation seeds 60-89).
- Optimizer: learning rate 2.4e-4, cosine schedule, 50 warm-up steps, effective batch 16, 1 epoch (900 steps), bf16,
  gradient checkpointing.
- Hardware: one NVIDIA RTX 4000 Ada (20 GB), 2.6 h. Library versions: transformers 5.24.1, trl 1.19.0, peft 0.22.0.

## Use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(base, "<this-repo-id>")
tok = AutoTokenizer.from_pretrained("<this-repo-id>")
```

In the project, run `python -m training.evaluate_llm --set adapter=<path>` to reproduce the table above.

## Limitations

- The model is trained for this environment's prompt format and action schema only. It is not a general
  data-cleaning assistant.
- It imitates the rule-based policy, including that policy's blind spots.
