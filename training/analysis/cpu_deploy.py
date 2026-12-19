"""Can a small data-cleaning agent run on an ordinary laptop CPU? Speed, memory and score without a GPU.

Loads base model + LoRA adapter (merged) on the CPU in one of three precisions and runs greedy episodes:

* ``fp32``  - plain float32 weights;
* ``bf16``  - bfloat16 weights (half the memory; fast only on CPUs with bf16 support);
* ``int8``  - float32 model with every ``nn.Linear`` dynamically quantised to int8 (``torch.ao`` dynamic quantisation);
* ``--gguf FILE`` - a llama.cpp GGUF file from ``quantize_gguf.py`` (Q8_0, Q4_K_M, ...), run with llama.cpp's ``llama-server`` (CPU, local only).

Reports per precision: load time, resident memory after loading, mean and p90 seconds per agent action, and the grader
score. GPU is hidden. Run while nothing else is using the CPU, or the timings are meaningless.

    python -m training.analysis.cpu_deploy --model Qwen/Qwen2.5-0.5B-Instruct --adapter training/runs/sft/q05-sft/adapter \
        --precisions fp32 int8 --tasks easy-clean hard-clean --seeds 900 901 --threads 8
    python -m training.analysis.cpu_deploy --gguf training/runs/gguf/q05-sft-Q4_K_M.gguf --threads 8
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # must be set before torch is imported

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402


def rss_gb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 2**30


def load(model_name: str, adapter, precision: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(adapter or model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    if precision == "int8":
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return model, tok


class LlamaServerClient:
    """``chat.completions.create`` backed by llama.cpp's ``llama-server`` on this machine (CPU only, greedy).

    The chat template is the one stored in the GGUF file. ``rss_gb`` measures the server process.
    """

    def __init__(self, path: str, threads: int, max_new_tokens: int = 128, port: int = 8091) -> None:
        import subprocess
        import urllib.request

        from training.analysis.quantize_gguf import LLAMA_BIN

        exe = LLAMA_BIN / ("llama-server.exe" if os.name == "nt" else "llama-server")
        cmd = [
            str(exe),
            "-m",
            path,
            "-t",
            str(threads),
            "-c",
            "4096",
            "-ngl",
            "0",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--jinja",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.url, self.max_new_tokens = f"http://127.0.0.1:{port}", max_new_tokens
        for _ in range(600):
            try:
                if urllib.request.urlopen(self.url + "/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("llama-server did not start")
        self.chat = self
        self.completions = self

    def rss_gb(self) -> float:
        import psutil

        return psutil.Process(self.proc.pid).memory_info().rss / 2**30

    def close(self) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=30)

    def create(self, model: str, messages, temperature: float = 0.0, max_tokens: int = 400):
        import urllib.request

        body = {
            "messages": messages,
            "temperature": temperature,
            "top_k": 1 if temperature <= 0 else 40,
            "repeat_penalty": 1.0,
            "max_tokens": min(max_tokens, self.max_new_tokens),
            "seed": 0,
        }
        req = urllib.request.Request(
            self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        text = json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]["message"]["content"] or ""

        class _Msg:
            content = text

        class _Choice:
            message = _Msg()

        class _Resp:
            choices = [_Choice()]

        return _Resp()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="base model (not needed with --gguf)")
    ap.add_argument("--gguf", default=None, help="GGUF file to run instead of --model/--adapter")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--precisions", nargs="+", default=["fp32", "int8"])
    ap.add_argument("--tasks", nargs="+", default=["easy-clean", "medium-clean", "hard-clean"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[900, 901, 902])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-iterations", type=int, default=45)
    ap.add_argument("--out", default="results/gpu-2026-12/cpu_deploy")
    a = ap.parse_args()
    logging.disable(logging.WARNING)
    if a.gguf:  # file name <label>-<TYPE>.gguf
        stem = Path(a.gguf).stem
        a.label = a.label or stem.rsplit("-", 1)[0]
        a.precisions = ["gguf-" + stem.rsplit("-", 1)[1]]
    elif not a.model:
        ap.error("--model or --gguf is required")
    if len(a.precisions) > 1:  # one process per precision, so memory is measured for that model alone
        import subprocess
        import sys

        for precision in a.precisions:
            argv = [x for x in sys.argv[1:]]
            i = argv.index("--precisions")
            j = i + 1
            while j < len(argv) and not argv[j].startswith("--"):
                j += 1
            argv[i:j] = ["--precisions", precision]
            subprocess.run([sys.executable, "-m", "training.analysis.cpu_deploy", *argv], check=True)
        return 0

    import torch

    torch.set_num_threads(a.threads)
    from agents import LLMAgent, LocalEnv, run_episode
    from training.evaluate_llm import LocalChatClient

    label = a.label or (Path(a.adapter).parent.name if a.adapter else a.model.split("/")[-1])
    results = []
    for precision in a.precisions:
        t0 = time.perf_counter()
        if a.gguf:
            model, client = None, LlamaServerClient(a.gguf, a.threads)
        else:
            model, tok = load(a.model, a.adapter, precision)
            client = LocalChatClient(model, tok, 128)
        load_s, mem = time.perf_counter() - t0, (client.rss_gb() if a.gguf else rss_gb())
        timed = []
        orig = client.create

        def create(*args, _orig=orig, _timed=timed, **kw):
            s = time.perf_counter()
            r = _orig(*args, **kw)
            _timed.append(time.perf_counter() - s)
            return r

        client.create = create
        scores = {}
        for task in a.tasks:
            for seed in a.seeds:
                agent = LLMAgent(client=client, model=label, max_retries=2, api_retries=0)
                res = run_episode(agent, LocalEnv(), task, seed, max_iterations=a.max_iterations)
                scores.setdefault(task, []).append(res.final_score)
        row = {
            "label": label,
            "precision": precision,
            "threads": a.threads,
            "load_s": round(load_s, 1),
            "rss_gb": round(mem, 2),
            "file_mib": round(Path(a.gguf).stat().st_size / 2**20, 1) if a.gguf else None,
            "calls": len(timed),
            "s_per_call_mean": round(float(np.mean(timed)), 2),
            "s_per_call_p90": round(float(np.percentile(timed, 90)), 2),
            "score": {t: round(float(np.mean(v)), 3) for t, v in scores.items()},
            "seeds": a.seeds,
        }
        print(json.dumps(row))
        results.append(row)
        if a.gguf:
            client.close()
        del model, client
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}_{a.precisions[0]}.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
