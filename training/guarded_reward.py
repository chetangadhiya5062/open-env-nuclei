"""Guarded GRPO reward: the environment's step reward plus two observable guards against reward hacking.

The step reward counts schema violations only. Overwriting a valid city with another valid city leaves that count
unchanged, so it costs 0.02, less than the 0.07 of a no-op. GRPO found and used this (docs/GPU_RESULTS.md 1.2).

* **Preservation guard.** A cell is *recoverable* if its true value follows from the cell itself and the schema
  ("  phoenix" -> "Phoenix", "82.99" -> 82.99, "03/02/2021" -> an ISO date). Changing what a recoverable cell means
  costs as much as fixing one cell earns. An edit that removes no issue also pays the no-op penalty.
* **Stall guard.** Repeating an action already tried in this episode, when it changes nothing, costs ``STALL_PENALTY``.
  Finishing an almost-clean table is then better than looping, while finishing a dirty one is still worse.

Neither guard uses the expert or the hidden clean table. (The base step reward's lost-row penalty does look up
ground-truth row ids, as it always has.)
"""

import copy
import json
from typing import Any, List, Optional, Sequence

import pandas as pd

from data_cleaning_env.schema import ID_COLUMN, SCHEMA, ColumnSpec
from data_cleaning_env.server.data_cleaning_env_environment import NOOP_PENALTY, SHAPING_SCALE
from data_cleaning_env.server.operations import _parse_date, _to_number
from data_cleaning_env.server.quality import is_placeholder, normalize_ws
from training.rewards import INVALID_REWARD, _replay, _text, lookahead_action, score_action

STALL_PENALTY = 0.5


def recover(value: Any, spec: ColumnSpec) -> Optional[Any]:
    """The value a cell unambiguously stands for, or None if the cell does not determine it."""
    if value is None or pd.isna(value) or is_placeholder(value):
        return None
    if spec.kind in ("int", "float", "id"):
        num = _to_number(value)
        if pd.isna(num) or (spec.valid_range and not spec.valid_range[0] <= num <= spec.valid_range[1]):
            return None
        return round(float(num), 6)
    if spec.kind == "date":
        return _parse_date(value)
    key = normalize_ws(str(value)).casefold()
    if spec.allowed is not None and key not in {a.casefold() for a in spec.allowed}:
        return None
    return key


def damaged_cells(before: pd.DataFrame, after: pd.DataFrame) -> int:
    """Recoverable cells whose meaning changed. Row-dropping actions are covered by the lost-row penalty instead."""
    if len(before) != len(after):
        return 0
    n = 0
    for spec in SCHEMA:
        a, b = before[spec.name], after[spec.name]
        if a.equals(b):
            continue
        for old, new in zip(a.tolist(), b.tolist(), strict=True):
            meaning = recover(old, spec)
            n += meaning is not None and recover(new, spec) != meaning
    return n


def preserve_action(task_id: str, seed: int, prefix: str, reply: str) -> float:
    """Preservation guard only (``reward.kind=preserve``)."""
    return guarded_action(task_id, seed, prefix, reply, stall=False)


def lookahead_preserve_action(task_id: str, seed: int, prefix: str, reply: str) -> float:
    """Lookahead reward plus the preservation guard (``reward.kind=lookahead_preserve``). Uses the expert."""
    guard = preserve_action(task_id, seed, prefix, reply) - score_action(task_id, seed, prefix, reply)
    return lookahead_action(task_id, seed, prefix, reply) + guard


def guarded_action(task_id: str, seed: int, prefix: str, reply: str, stall: bool = True) -> float:
    from agents.llm_agent import validate_reply

    try:
        action = validate_reply(reply)
    except ValueError:
        return INVALID_REWARD
    env = copy.deepcopy(_replay(task_id, int(seed), prefix))
    before, q = env.df, env.quality
    obs = env.step(action)
    if not obs.last_action_ok:
        return INVALID_REWARD
    reward = float(obs.reward or 0.0)
    if action.action_type == "finish":
        return reward
    if env.df.equals(before):
        return reward - (STALL_PENALTY if stall and action.to_payload() in json.loads(prefix) else 0.0)
    if env.quality <= q:
        reward -= NOOP_PENALTY
    return reward - SHAPING_SCALE * damaged_cells(before, env.df) / env.initial_cells


def guarded_env_reward(
    completions: Sequence[Any], task_id: Sequence[str], seed: Sequence[int], prefix: Sequence[str], **_
) -> List[float]:
    return [guarded_action(t, s, p, _text(c)) for c, t, s, p in zip(completions, task_id, seed, prefix, strict=True)]


def preserve_env_reward(
    completions: Sequence[Any], task_id: Sequence[str], seed: Sequence[int], prefix: Sequence[str], **_
) -> List[float]:
    return [preserve_action(t, s, p, _text(c)) for c, t, s, p in zip(completions, task_id, seed, prefix, strict=True)]


def lookahead_preserve_env_reward(
    completions: Sequence[Any], task_id: Sequence[str], seed: Sequence[int], prefix: Sequence[str], **_
) -> List[float]:
    return [
        lookahead_preserve_action(t, s, p, _text(c))
        for c, t, s, p in zip(completions, task_id, seed, prefix, strict=True)
    ]


def damage(dirty: pd.DataFrame, final: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Evaluation metric: what an agent did to cells that already carried the right value (uses ground truth).

    A cell counts as correct if its meaning in the dirty table equals the true one, whatever its formatting.
    ``corrupted_rate`` is the share of those whose meaning changed, ``lost_rate`` the share whose row disappeared.
    """

    def by_id(df: pd.DataFrame) -> dict:
        out: dict = {}
        for row in df.to_dict("records"):
            key = _to_number(row[ID_COLUMN])
            if not pd.isna(key):
                out.setdefault(int(key), row)
        return out

    start, end = by_id(dirty), by_id(final)
    correct = corrupted = lost = 0
    for rid, true_row in by_id(truth).items():
        for spec in SCHEMA:
            meaning = recover(true_row[spec.name], spec)
            if spec.name == ID_COLUMN or rid not in start or recover(start[rid][spec.name], spec) != meaning:
                continue
            correct += 1
            if rid not in end:
                lost += 1
            elif recover(end[rid][spec.name], spec) != meaning:
                corrupted += 1
    return {"corrupted_rate": corrupted / max(1, correct), "lost_rate": lost / max(1, correct)}
