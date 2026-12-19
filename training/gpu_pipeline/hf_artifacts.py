"""Move trained LoRA adapters between this machine and one Hugging Face model repo (git keeps only the small files).

    python training/gpu_pipeline/hf_artifacts.py upload      # training/runs/{sft,grpo}/*/adapter -> the repo
    python training/gpu_pipeline/hf_artifacts.py download    # the repo -> training/runs/{sft,grpo}/*/adapter
    python training/gpu_pipeline/hf_artifacts.py list

The repo (default ``chetangadhiya017/open-env-nuclei-runs``) is created private; make it public on the website if
wanted. Each adapter sits at ``<kind>/<run-name>/`` (kind = sft or grpo) next to its ``run.json``. Uploads skip
optimizer checkpoints. Needs ``hf auth login`` with a write token first (download of a private repo too).
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS = REPO_ROOT / "training" / "runs"
KINDS = ("sft", "grpo")


def local_adapters():
    for kind in KINDS:
        for d in sorted((RUNS / kind).glob("*/adapter")):
            if (d / "adapter_model.safetensors").exists():
                yield kind, d.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["upload", "download", "list"])
    ap.add_argument("--repo", default="chetangadhiya017/open-env-nuclei-runs")
    ap.add_argument("--only", nargs="*", default=None, help="run names to include (default: all)")
    a = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    if a.action == "list":
        for f in sorted(api.list_repo_files(a.repo)):
            if f.endswith("adapter_model.safetensors"):
                print(f.rsplit("/", 2)[0])
        return 0
    if a.action == "upload":
        api.create_repo(a.repo, private=True, exist_ok=True)
        for kind, run in local_adapters():
            if a.only and run.name not in a.only:
                continue
            print(f"upload {kind}/{run.name}", flush=True)
            api.upload_folder(
                repo_id=a.repo,
                folder_path=str(run),
                path_in_repo=f"{kind}/{run.name}",
                allow_patterns=["adapter/*", "run.json", "README.md"],
                ignore_patterns=["adapter/ref/*"],
                commit_message=f"{kind}/{run.name}",
            )
        return 0
    pats = [f"{k}/{n}/**" for k in KINDS for n in a.only] if a.only else None
    snapshot_download(a.repo, local_dir=str(RUNS), allow_patterns=pats)
    print("adapters in", RUNS, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
