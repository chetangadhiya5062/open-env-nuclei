# Resume the GPU research on another machine

Written 12 December 2026, when the work moved from the college RTX 4000 Ada (20 GB) to the RTX 6000 Ada (48 GB,
256 GB RAM). Everything runs locally: no cloud machines and no hosted model APIs.

## Where things stand

- **Code, configs, datasets, logs and small results** are on GitHub, branch `gpu-runs-2026-12`.
  Results and every run's `run.json` are in `results/gpu-2026-12/`, step logs in `training/logs/`.
- **Trained LoRA adapters** are on Hugging Face, private repo `chetangadhiya017/open-env-nuclei-runs`
  (`sft/<run>/adapter`, `grpo/<run>/adapter`). Optimizer checkpoints were not kept.
- **Findings so far:** `docs/GPU_RESULTS.md` (sections 1 to 1.5). Related work: `docs/RELATED_WORK.md`.
- **Done:** 1.5B SFT and every 1.5B GRPO experiment (reward diagnosis, lookahead reward, on-policy states, guarded and
  preservation rewards, three seeds, fresh seeds 900-919, damage metric); 0.5B untrained / SFT / GRPO; 3B untrained;
  7B untrained / SFT / GRPO-from-SFT (4-bit).
- **Not done yet**, in the order `training/gpu_pipeline/next_runs.sh` runs it: 3B SFT and GRPO (the SFT was cut off by
  a restart); 7B fresh seeds; SmolLM2 1.7B and 360M; Phi-3.5-mini; Qwen2.5-14B and 32B untrained and SFT (4-bit);
  round-1 GRPO for 7B, 14B and 32B (4-bit); CPU-only deployment test and the GGUF quantization study.
  With 48 GB, 32B QLoRA training fits (at least 26 GB per Unsloth's requirements table); it did not on 20 GB.

## 1. Set up (once, Windows; Linux notes in brackets)

Needs Git, Git Bash, Python 3.12 and an NVIDIA driver. Pick a work folder with ~300 GB free (the 32B model alone is
65 GB), for example `D:\work`.

```powershell
cd D:\work
git clone -b gpu-runs-2026-12 https://github.com/chetangadhiya5062/open-env-nuclei.git
cd open-env-nuclei
py -3.12 -m venv .venv                                    # [Linux: python3.12 -m venv .venv]
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[dev]" -r training/requirements-gpu.txt bitsandbytes psutil
.venv\Scripts\python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_available())"
.venv\Scripts\python -m pytest -q                         # all tests should pass
```

The runs here used torch 2.11.0+cu128, transformers 5.24.1, trl 1.19.0, peft 0.22.0, bitsandbytes 0.50.2.

## 2. Hugging Face login and the trained adapters

```powershell
.venv\Scripts\hf auth login            # paste a token with write access, from huggingface.co/settings/tokens
.venv\Scripts\python training\gpu_pipeline\hf_artifacts.py download
```

This puts every adapter back under `training/runs/`, so the queue skips the finished runs. Models download by
themselves on first use into `<work folder>\hf_cache` (set `HF_HOME` to put them elsewhere).

## 3. Run the queue

In Git Bash, from the repo folder:

```bash
bash training/gpu_pipeline/next_runs.sh          # Linux: nohup bash training/gpu_pipeline/next_runs.sh &
tail -f training/logs/next_runs_status.log       # one START / END line per step
```

To run it in the background on Windows, so closing the window does not stop it:

```powershell
Start-Process -WindowStyle Hidden -FilePath "C:\Program Files\Git\bin\bash.exe" -ArgumentList "training/gpu_pipeline/next_runs.sh"
```

After a shutdown, start the same command again: finished steps are skipped, and SFT and GRPO continue from their
newest checkpoint. A step that fails is logged with `rc=1` and the queue moves on. Look at `training/logs/<step>.log`.
`training/gpu_pipeline/list_chains.ps1` lists running queue and training processes.

The batch settings were tuned for 20 GB. With 48 GB, larger batches are possible; keep `gradient_accumulation_steps
× per_device_train_batch_size = 32` so results stay comparable with the 1.5B runs.

## 4. Save results (after each batch of runs)

```bash
bash training/gpu_pipeline/collect_results.sh                 # small files -> results/gpu-2026-12
.venv/Scripts/python training/gpu_pipeline/hf_artifacts.py upload
git add -A results training/logs && git commit -m "Results: ..." && git push
```

## 5. Unsloth (optional)

The old PC used a separate environment for Unsloth, so it could not break the main one. Same here:
`py -3.12 -m venv ..\venv-unsloth`, then install torch (as above), `torchao`, then `unsloth`. Comparing its speed and
memory against `training/train_sft.py` and `train_grpo.py` on the same model and steps is still to do.

## 6. Quantization study tools (CPU-only, optional)

`training/gpu_pipeline/cpu_study.sh` (the end of the queue) also needs, next to the repo folder:

- `tools/llama.cpp`: `git clone --depth 1 https://github.com/ggml-org/llama.cpp tools/llama.cpp` (the converter);
- `tools/llama-bin`: the official Windows CPU build `llama-<build>-bin-win-cpu-x64.zip` from
  https://github.com/ggml-org/llama.cpp/releases, unzipped (`llama-quantize.exe`, `llama-server.exe`);
- `venv-quant`: `py -3.12 -m venv venv-quant`, then install torch (CPU), `-r tools/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt`,
  `"huggingface-hub<1.0"`, `peft`, `accelerate` and `pip install -e tools/llama.cpp/gguf-py`.

Without them the GGUF part is skipped and only the PyTorch fp32 / int8 CPU test runs. The llama.cpp server is only
started on `127.0.0.1` for scoring and stopped afterwards.
