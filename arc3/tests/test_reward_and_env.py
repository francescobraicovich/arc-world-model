"""The reward as one function (reward.py) and the environment defects fixed on 2026-10-30 (docs/PLAN.md, E1 and E4)."""
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from action_space import ARCActionSpace
from env import ARCEnv
from reward import REWARD_VERSION, RewardConfig, maximum_overlap, step_outcome
from solvers import get_actions, list_keys

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "tests/fixtures/reward_v1_golden.json"


def build_env(seed=0):
    return ARCEnv(REPO / "data/challenges.json", REPO / "data/solutions.json",
                  action_space=ARCActionSpace(mode="factorized", preset="default"), seed=seed)


def test_reward_v1_reproduces_what_step_returned_before_it_became_a_function():
    """tests/fixtures/reward_v1_golden.json holds 943 transitions (prev, next, target grids) with the reward,
    `terminated` and `truncated` that ARCEnv.step() returned before the formula moved to reward.py (env.py of
    commit 27c9229): 669 from solver runs and random walks on the 186 challenges, which all keep their shape, and
    274 from random start and target grids of different shapes, which reach the shape penalty and the sub-block
    plateau. The new function must match exactly."""
    records = json.loads(GOLDEN.read_text())
    assert len(records) == 943
    for record in records:
        prev, nxt, target = (np.array(record[k], dtype=np.int8) for k in ("prev", "next", "target"))
        reward, terminated, truncated = step_outcome(prev, nxt, target)
        assert reward == record["reward"]
        assert terminated == record["terminated"]
        assert truncated == record["truncated"]


def test_golden_fixture_covers_every_branch_of_the_reward():
    records = json.loads(GOLDEN.read_text())
    rewards = [r["reward"] for r in records]
    assert any(r["terminated"] for r in records)
    assert any(r["truncated"] and not r["terminated"] for r in records)
    assert any(r["prev"] == r["next"] for r in records), "no-ops"
    assert any(r > 0 and not rec["terminated"] for r, rec in zip(rewards, records)), "an improving step"
    assert any(np.array(r["next"]).shape != np.array(r["target"]).shape for r in records), "a wrong shape"


def test_env_step_returns_what_the_reward_function_says():
    env = build_env()
    space = env.action_space
    rng = np.random.default_rng(3)
    checked = 0
    for key in list_keys():
        env.reset(options={"key": key, "index": 0})
        for _ in range(4):
            action = {"colour": int(rng.integers(space._C)), "selection": int(rng.integers(space._S)),
                      "transform": int(rng.integers(space._T))}
            _, reward, terminated, truncated, _ = env.step(action)
            view = env._last_render
            expected = step_outcome(view["before"], view["after"], view["target"], env.reward_config)
            assert (reward, terminated, truncated) == expected
            checked += 1
            if terminated or truncated:
                break
    assert checked >= len(list_keys())


def test_reward_constants_are_versioned_and_exported_for_the_data_manifest():
    manifest = RewardConfig().manifest()
    assert manifest == {"version": REWARD_VERSION, "scale": 100, "step_penalty": 1, "shape_penalty": 1,
                        "no_change_penalty": 5, "trunc_penalty": 100, "completion_bonus": 25}
    env = ARCEnv(REPO / "data/challenges.json", REPO / "data/solutions.json",
                 action_space=ARCActionSpace(mode="factorized", preset="default"), completion_bonus=7)
    assert env.reward_config.completion_bonus == 7


def test_overlap_still_reads_one_for_a_grid_that_contains_the_target():
    """Kept on purpose (docs/PLAN.md E13): this documents the behaviour so a change to it is a decision."""
    target = np.array([[1, 2], [3, 4]])
    bigger = np.zeros((4, 4), dtype=int)
    bigger[1:3, 1:3] = target
    assert maximum_overlap(bigger, target) == 1.0
    assert maximum_overlap(target, target) == 1.0


def test_e1_the_env_no_longer_carries_the_removed_branching():
    assert "max_branch" not in inspect.signature(ARCEnv.__init__).parameters
    env = build_env()
    assert not hasattr(env, "_frontier") and not hasattr(env, "_info_q")


def test_e4_evaluate_sequence_scores_the_test_pair_too():
    env = build_env()
    key = list_keys()[0]
    actions = get_actions(key, env.action_space)
    n_train = len(env._challenges[key]["train"])
    with_test = env.evaluate_sequence(key, actions, render=False)
    without = env.evaluate_sequence(key, actions, render=False, include_test=False)
    assert [r["pair_idx"] for r in with_test][-1] == n_train
    assert len(with_test) == len(without) + 1
    test_result = with_test[-1]
    assert test_result["solved"], "the stored solver must solve the test pair as well"
    assert np.array_equal(test_result["target"], np.array(env._solutions[key]))
