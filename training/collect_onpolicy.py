"""Collect GRPO prompts from the states a trained LLM policy actually visits (DAgger-style state augmentation).

The default GRPO prompts are states on the rule-based expert's trajectories (optionally after a few random
actions). A policy trained only on those states never sees the states its own mistakes lead to, for example a loop
of repeated no-op actions late in a hard episode. This script runs a policy (base model + adapter, greedy) on
GRPO-split seeds, records the action sequence, and writes one prompt-only record per visited state in the same
format as ``training/datasets/grpo/train.jsonl.gz`` (``prompt``, ``task_id``, ``seed``, ``prefix``).

    python -m training.collect_onpolicy --adapter training/runs/grpo/q15-grpo-base-long/adapter \
        --task hard-clean --seeds 1100 1125 --out training/runs/onpolicy/q15-grpo-600_hard.jsonl.gz
"""

import argparse
import gzip
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger("training.collect_onpolicy")


def states_from_actions(task_id: str, seed: int, payloads, max_states: int, rng: np.random.Generator):
    """Replay ``payloads`` and return prompt records for (a subsample of) the visited states."""
    from agents.llm_agent import HISTORY_LENGTH, SYSTEM_PROMPT, format_observation
    from data_cleaning_env.models import DataCleaningAction
    from data_cleaning_env.server.data_cleaning_env_environment import DataCleaningEnvironment
    from training.build_datasets import _history_line

    env = DataCleaningEnvironment()
    obs = env.reset(task_id=task_id, seed=seed)
    history, prefix, rows = [], [], []
    for step, payload in enumerate(payloads):
        if obs.done:
            break
        user = format_observation(obs, history[-HISTORY_LENGTH:])
        rows.append(
            {
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                "task_id": task_id,
                "seed": int(seed),
                "step": step,
                "source": "onpolicy",
                "prefix": json.dumps(prefix),
            }
        )
        obs = env.step(DataCleaningAction(**payload))
        prefix.append(payload)
        history.append(_history_line(payload, obs))
    if len(rows) > max_states:
        idx = sorted(rng.choice(len(rows), max_states, replace=False))
        rows = [rows[i] for i in idx]
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--task", default="hard-clean")
    ap.add_argument("--seeds", type=int, nargs=2, required=True, help="half-open range [a, b) of GRPO-split seeds")
    ap.add_argument("--max-states", type=int, default=16, help="states kept per episode (uniform subsample)")
    ap.add_argument("--max-iterations", type=int, default=45)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from agents import LLMAgent, LocalEnv, run_episode
    from training.evaluate_llm import LocalChatClient, load_model

    model, tok, _ = load_model({"model": {"name": a.model}, "adapter": a.adapter, "device": "auto"})
    client = LocalChatClient(model, tok, 128)
    rng = np.random.default_rng(a.seeds[0])
    rows, stats = [], []
    for seed in range(*a.seeds):
        payloads = []
        res = run_episode(
            LLMAgent(client=client, model="collect", max_retries=2, api_retries=0),
            LocalEnv(),
            a.task,
            seed,
            on_step=lambda _i, act, _o, acc=payloads: acc.append(act.to_payload()),
            max_iterations=a.max_iterations,
        )
        ep_rows = states_from_actions(a.task, seed, payloads, a.max_states, rng)
        rows.extend(ep_rows)
        stats.append(res.as_dict())
        logger.info("seed %d: steps=%d score=%.3f states=%d", seed, res.steps, res.final_score, len(ep_rows))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    out.with_suffix("").with_suffix(".episodes.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    logger.info("wrote %d states from %d episodes -> %s", len(rows), len(stats), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
