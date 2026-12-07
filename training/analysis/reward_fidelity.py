"""How well does each GRPO reward agree with the hidden grader? (CPU only; ground truth is used for measurement only.)

For GRPO prompt states, score a fixed set of candidate actions with each reward and with the true change in grader
score. Reports, over valid non-finish actions: how often a harmful action beats a no-op, how often a helpful action
loses to one, and how often the reward's top action is harmful.

    python -m training.analysis.reward_fidelity --states 150
"""

import argparse
import copy
import gzip
import json
import logging
import random
from pathlib import Path

NOOP_EPS = 1e-9


def candidates(rng: random.Random):
    from data_cleaning_env.schema import CITIES, PLANS, SCHEMA

    out = [{"action_type": "drop_duplicates"}, {"action_type": "strip_whitespace"}]
    for c in SCHEMA:
        n = c.name
        if c.is_numeric:
            out += [{"action_type": "cast_type", "column_name": n, "target_type": t} for t in ("int", "float", "str")]
            out += [{"action_type": "fill_missing", "column_name": n, "strategy": s} for s in ("median", "mean")]
            out += [{"action_type": "fill_missing", "column_name": n, "strategy": "constant", "value": "0"}]
            out += [{"action_type": "clip_outliers", "column_name": n}]
        elif c.kind != "id":
            out += [{"action_type": "fill_missing", "column_name": n, "strategy": "mode"}]
        if c.kind == "date":
            out += [{"action_type": "fix_dates", "column_name": n}]
        if c.kind == "cat":
            out += [{"action_type": "standardize_categories", "column_name": n}]
            vals = CITIES if n == "city" else PLANS
            a, b = rng.sample(vals, 2)
            out += [{"action_type": "standardize_categories", "column_name": n, "mapping": {a: b}}]
            out += [{"action_type": "standardize_categories", "column_name": n, "mapping": {v: b for v in vals}}]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", type=int, default=150)
    ap.add_argument("--files", nargs="+", default=["training/datasets/grpo/train.jsonl.gz"])
    ap.add_argument("--out", default="results/gpu-2026-12/reward_fidelity.json")
    a = ap.parse_args()
    logging.disable(logging.INFO)

    from data_cleaning_env.models import DataCleaningAction
    from data_cleaning_env.server.grader import grade
    from training.guarded_reward import guarded_action, lookahead_preserve_action, preserve_action
    from training.rewards import _replay, lookahead_action, score_action

    rng = random.Random(0)
    rows = []
    for f in a.files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh]
    rows = rng.sample(rows, min(a.states, len(rows)))
    rewards = {
        "step": score_action,
        "lookahead": lookahead_action,
        "guarded": guarded_action,
        "preserve": preserve_action,
        "lookahead_preserve": lookahead_preserve_action,
    }
    noop_reward = {"step": -0.07, "guarded": -0.07, "preserve": -0.07}
    stat = {
        k: {"harmful": 0, "harmful_beats_noop": 0, "helpful": 0, "helpful_loses": 0, "top_harmful": 0} for k in rewards
    }
    n_states = 0
    for r in rows:
        key = (r["task_id"], r["seed"], r["prefix"])
        base = _replay(*key)
        before = grade(base.df, base.truth)["score"]
        acts = []
        for payload in candidates(rng):
            env = copy.deepcopy(base)
            obs = env.step(DataCleaningAction(**payload))
            if obs.last_action_ok:
                same = env.df.equals(base.df)
                acts.append((json.dumps(payload), grade(env.df, env.truth)["score"] - before, same))
        noop = next((x[0] for x in acts if x[2]), None)
        if noop is None:
            continue
        n_states += 1
        for name, fn in rewards.items():
            ref = noop_reward.get(name)
            if ref is None:
                ref = fn(*key, noop)
            scored = [(fn(*key, p), d) for p, d, same in acts if not same]
            s = stat[name]
            for val, d in scored:
                if d < -NOOP_EPS:
                    s["harmful"] += 1
                    s["harmful_beats_noop"] += val > ref + 1e-6
                elif d > NOOP_EPS:
                    s["helpful"] += 1
                    s["helpful_loses"] += val <= ref + 1e-6
            if scored:
                best = max(scored, key=lambda x: x[0])
                s["top_harmful"] += best[0] > ref + 1e-6 and best[1] < -NOOP_EPS
    result = {"states": n_states, "files": a.files, "rewards": stat}
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
