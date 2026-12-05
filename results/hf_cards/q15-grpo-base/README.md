---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - grpo
  - reinforcement-learning
  - trl
  - data-cleaning
  - openenv
  - agent
---

# Qwen2.5-1.5B data-cleaning agent (LoRA, GRPO only, no demonstrations)

A LoRA adapter for [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). It was trained
by reinforcement learning (GRPO) directly on the base model, with the data-cleaning environment of
[open-env-nuclei](https://github.com/chetangadhiya5062/open-env-nuclei) as the only teacher. It never saw an expert
action. At each step, the model reads a description of a messy table and replies with one JSON cleaning action. The
environment applies the action, and its step reward is the training signal.

## Results (test seeds 0-9, never used in training or model selection)

Environment grader score, mean ± std over 10 seeds, greedy decoding:

| agent | easy-clean | medium-clean | hard-clean | invalid actions |
|---|---|---|---|---|
| do-nothing | 0.854 | 0.795 | 0.608 | 0% |
| Qwen2.5-1.5B-Instruct, zero-shot | 0.876 ± 0.033 | 0.894 ± 0.048 | 0.669 ± 0.056 | 74% / 30% / 33% |
| **this adapter (GRPO, 200 steps, repo root)** | **0.954 ± 0.018** | **0.939 ± 0.016** | **0.751 ± 0.027** | 0% / 0% / 9% |
| GRPO, 600 steps (subfolder `steps-600`) | 0.964 ± 0.006 | 0.958 ± 0.003 | 0.714 ± 0.004 | 0% / 0% / 2.9% |
| SFT on expert demonstrations (for comparison) | 0.967 ± 0.005 | 0.960 ± 0.003 | 0.968 ± 0.003 | 0% |
| rule-based expert | 0.967 ± 0.006 | 0.960 ± 0.004 | 0.968 ± 0.003 | 0% |

Reinforcement learning alone removes almost all invalid actions and closes most of the gap to the expert on the easy
and medium tasks. On hard-clean it is still well below the expert. Training 3× longer (600 steps, 2,400 prompts)
brings easy and medium to within 0.003 of the expert, but hard-clean drops from 0.751 to 0.714. The batch reward
plateaued at about 0.6 after roughly 200 steps. From then on, most groups had zero reward spread (all 8 samples
alike), so learning stalled. Neither version is better on every task, so both are published: the 200-step adapter
at the repo root and the 600-step adapter in `steps-600/`.

A related finding from the same project: GRPO started from the SFT model learns nothing. The SFT policy is
near-deterministic, so all 8 samples per prompt get the same reward and the group-relative advantage is zero. Starting
from the base model keeps enough diversity for GRPO to work.

## Training

- Prompts: 800 environment states from GRPO seeds 1100-1499, each with a replayable action prefix. Reward: the
  environment's own step reward for the generated action (-1 for an invalid reply), plus a 0.1 bonus for a bare JSON
  reply.
- GRPO (trl 1.19.0): 8 generations per prompt, effective batch 32 completions, 200 steps, learning rate 2e-5
  (cosine, 20 warm-up steps), KL β 0.02, temperature 1.0, at most 96 new tokens.
- LoRA: r 16, alpha 32, dropout 0.05, all linear layers, bf16, gradient checkpointing.
- Hardware: one NVIDIA RTX 4000 Ada (20 GB), 1.9 h (200 steps) and 6.6 h (600 steps, same settings).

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
- To load the 600-step version: `PeftModel.from_pretrained(base, "<this-repo-id>", subfolder="steps-600")`.
