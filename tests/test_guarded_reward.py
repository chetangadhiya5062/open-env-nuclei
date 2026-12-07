"""The guarded GRPO reward must never punish the expert and must close the overwrite loophole."""

import json

import pytest

from agents import RuleBasedAgent
from data_cleaning_env.server.data_cleaning_env_environment import DataCleaningEnvironment
from training.guarded_reward import guarded_action
from training.rewards import score_action

NOOP = -0.07


@pytest.mark.parametrize("task", ["easy-clean", "medium-clean", "hard-clean"])
def test_expert_actions_are_not_penalised(task):
    env = DataCleaningEnvironment()
    obs = env.reset(task_id=task, seed=1100)
    agent = RuleBasedAgent()
    agent.reset(1100)
    prefix = []
    while not obs.done:
        payload = agent.act(obs).to_payload()
        args = (task, 1100, json.dumps(prefix), json.dumps(payload))
        assert guarded_action(*args) == pytest.approx(score_action(*args))
        obs = env.step(agent_action(payload))
        prefix.append(payload)


def agent_action(payload):
    from data_cleaning_env.models import DataCleaningAction

    return DataCleaningAction(**payload)


def test_overwriting_valid_values_is_worse_than_a_noop():
    plan = json.dumps(
        {
            "action_type": "standardize_categories",
            "column_name": "plan",
            "mapping": {"basic": "pro", "enterprise": "pro"},
        }
    )
    assert score_action("easy-clean", 0, "[]", plan) > NOOP  # the loophole in the step reward
    assert guarded_action("easy-clean", 0, "[]", plan) < NOOP
    cents = json.dumps({"action_type": "cast_type", "column_name": "monthly_spend", "target_type": "int"})
    assert guarded_action("easy-clean", 0, "[]", cents) < NOOP


def test_repeating_a_noop_costs_more_than_trying_it_once():
    noop = {"action_type": "fix_dates", "column_name": "signup_date"}
    first = guarded_action("easy-clean", 0, "[]", json.dumps(noop))
    again = guarded_action("easy-clean", 0, json.dumps([noop]), json.dumps(noop))
    assert first == pytest.approx(NOOP)
    assert again == pytest.approx(NOOP - 0.5)


def test_damage_metric():
    from data_cleaning_env.server.datagen import generate
    from training.guarded_reward import damage

    dirty, truth = generate("hard-clean", 0)
    assert damage(dirty, dirty, truth) == {"corrupted_rate": 0.0, "lost_rate": 0.0}
    assert damage(dirty, truth, truth) == {"corrupted_rate": 0.0, "lost_rate": 0.0}
    assert damage(dirty, truth.assign(city="New York"), truth)["corrupted_rate"] > 0.05
    assert damage(dirty, truth.iloc[: len(truth) // 2], truth)["lost_rate"] == pytest.approx(0.5, abs=0.05)
