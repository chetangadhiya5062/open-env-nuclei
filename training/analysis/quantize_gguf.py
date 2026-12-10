"""Export a trained agent to GGUF (llama.cpp) at several quantisation levels, for laptops without a GPU.

Merges the LoRA adapter into its base model (float16), converts it with llama.cpp's ``convert_hf_to_gguf.py`` and
quantises it with llama.cpp's ``llama-quantize``. Writes ``<out>/<label>-<TYPE>.gguf`` plus ``sizes.json``.
Score, speed and memory of each file: ``training/analysis/cpu_deploy.py --gguf <file>``.

Needs a llama.cpp source checkout (for the converter) and its prebuilt binaries (for ``llama-quantize``), by default
in ``<workspace>/tools/llama.cpp`` and ``<workspace>/tools/llama-bin`` (official release zip, CPU build):

    python -m training.analysis.quantize_gguf --model Qwen/Qwen2.5-0.5B-Instruct \
        --adapter training/runs/grpo/q05-grpo-la-onpol/adapter --types Q8_0 Q4_K_M Q3_K_M Q2_K
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[3] / "tools"
LLAMA_CPP, LLAMA_BIN = TOOLS / "llama.cpp", TOOLS / "llama-bin"
TYPES = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]


def merge(model: str, adapter, dest: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float16)
    if adapter:
        from peft import PeftModel

        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.save_pretrained(dest, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter or model).save_pretrained(dest)


def quantize(src: Path, dst: Path, qtype: str) -> None:
    exe = LLAMA_BIN / ("llama-quantize.exe" if sys.platform == "win32" else "llama-quantize")
    subprocess.run([str(exe), str(src), str(dst), qtype], check=True, stdout=subprocess.DEVNULL)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--types", nargs="+", default=["Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K"], choices=TYPES)
    ap.add_argument("--out", default="training/runs/gguf")
    ap.add_argument("--keep-f16", action="store_true", help="keep the unquantised float16 GGUF")
    a = ap.parse_args()
    label = a.label or (Path(a.adapter).parent.name if a.adapter else a.model.split("/")[-1])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f16 = out / f"{label}-F16.gguf"
    with tempfile.TemporaryDirectory() as tmp:
        merge(a.model, a.adapter, Path(tmp))
        cmd = [sys.executable, str(LLAMA_CPP / "convert_hf_to_gguf.py"), tmp, "--outfile", str(f16), "--outtype", "f16"]
        subprocess.run(cmd, check=True)
    sizes = {"F16": round(f16.stat().st_size / 2**20, 1)}
    for qtype in a.types:
        dst = out / f"{label}-{qtype}.gguf"
        quantize(f16, dst, qtype)
        sizes[qtype] = round(dst.stat().st_size / 2**20, 1)
        print(f"{dst.name}: {sizes[qtype]} MiB", flush=True)
    if not a.keep_f16:
        f16.unlink()
    meta = out / "sizes.json"
    allsizes = json.loads(meta.read_text()) if meta.exists() else {}
    allsizes[label] = {"model": a.model, "adapter": a.adapter, "mib": sizes}
    meta.write_text(json.dumps(allsizes, indent=1) + "\n", encoding="utf-8")
    shutil.rmtree(out / "__pycache__", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
