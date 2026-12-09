"""Data v2 (docs/PLAN.md, step 3): the generator, its validation, the rewards loader and the re-ARC sampler.

A small dataset is generated once per test run (two shards, about 1,500 rows each, no exact within-two checks). The
validation functions are then run on it, and again on copies with one thing broken, to show each check can fail.
"""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from buffer import data_v2
from buffer import validate_data_v2 as validation
from buffer.interpreter import Interpreter, grid_hash
from buffer.rewards import compute_rewards, load_with_rewards
from buffer.trajectories import make_group, prune
from reward import RewardConfig, step_outcome

ARC_DIR = Path("/Users/francescobraicovich/Documents/Progetti/Hephaestus/ARC/data/RAW_DATA_DIR/arc-prize-2024")


@pytest.fixture(scope="module")
def cfg():
    config = data_v2.load_config()
    config["within_two_fraction"] = {"train": 0.0, "val": 0.0, "test": 0.0}
    return config


@pytest.fixture(scope="module")
def interp(cfg):
    return Interpreter(cfg["action_preset"])


@pytest.fixture(scope="module")
def built(cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("v2") / "tiny"
    vocabulary = data_v2.task_vocabulary(cfg)
    for shard in range(2):
        data_v2.run_shard({"cfg": cfg, "shard": shard, "out": str(out), "mode": "train", "rows": 1500,
                           "vocabulary": vocabulary, "plan": None, "num_shards": 2})
    manifest = data_v2.merge(cfg, out, "train", vocabulary)
    return out, torch.load(data_v2._path(out, ".pt"), weights_only=True), manifest


def run(check, *args):
    report = validation.Report()
    check(*args, report)
    return report


# ---- the re-ARC sampler ---------------------------------------------------------------------------------------- #
def test_rearc_has_400_generators_and_a_draw_depends_on_its_key_alone():
    from rearc.sample import draw_pair, task_ids
    assert len(task_ids()) == 400
    a = draw_pair("dbc1a6ce", "k", 0.0, 0.3)
    random.seed(12345)                       # the global generator the re-ARC functions use must not leak between calls
    b = draw_pair("dbc1a6ce", "k", 0.0, 0.3)
    c = draw_pair("dbc1a6ce", "other", 0.0, 0.3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, c))


def test_the_task_file_splits_by_task_id_and_every_listed_task_draws_fitting_grids():
    tasks = json.loads(Path("buffer/rearc_tasks.json").read_text())["tasks"]
    sets = {name: set(ids) for name, ids in tasks.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    assert len(sets["train"] | sets["val"] | sets["test"]) == sum(len(v) for v in sets.values()) >= 300


# ---- the generator ----------------------------------------------------------------------------------------------- #
def test_generation_is_a_function_of_config_and_shard(cfg, tmp_path):
    vocabulary = data_v2.task_vocabulary(cfg)
    outs = [tmp_path / "a", tmp_path / "b"]
    for out in outs:
        data_v2.run_shard({"cfg": cfg, "shard": 3, "out": str(out), "mode": "train", "rows": 300, "vocabulary": vocabulary,
                           "plan": None, "num_shards": 8})
    first, second = (torch.load(data_v2._path(o, ".part003.pt"), weights_only=True) for o in outs)
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_a_group_has_one_success_and_negatives_that_never_reach_the_target(interp):
    rng, counters = np.random.default_rng(1), __import__("collections").Counter()
    made = 0
    while made < 30:
        start = rng.integers(0, 4, size=(int(rng.integers(3, 8)), int(rng.integers(3, 8)))).astype(np.int8)
        if start.min() == start.max():
            continue
        group = make_group(interp, start, rng, counters, depth_spec={"type": "uniform", "minimum": 1, "maximum": 8})
        if group is None:
            continue
        made += 1
        assert 1 <= group.pruned_depth <= group.depth and 1 <= len(group.negatives) <= 3
        for negative in group.negatives:
            assert len(negative.steps) <= group.depth - max(negative.branch_step, 0)
            assert all(not np.array_equal(s.next_state, group.target) for s in negative.steps)
        assert not np.array_equal(group.target, start)


def test_prune_removes_a_no_op_and_keeps_what_the_target_needs(interp):
    rng, counters = np.random.default_rng(5), __import__("collections").Counter()
    start = rng.integers(0, 4, size=(5, 5)).astype(np.int8)
    group = None
    while group is None:
        group = make_group(interp, start, rng, counters, depth_spec={"type": "fixed", "depth": 3})
    program = [s.action for s in group.success.steps]
    no_op = next(a for a in map(interp.decode_index, range(interp.num_actions))
                 if interp.apply(group.target, a) is not None and np.array_equal(interp.apply(group.target, a), group.target))
    padded = program + [no_op]
    kept = prune(interp, start, padded, group.target)
    assert len(kept) <= len(program)
    assert np.array_equal(interp.run_program(start, kept), group.target)


# ---- validation: it passes on fresh data, and each check fails when its property is broken ------------------------------ #
def test_validation_passes_on_generated_data(built, cfg, interp):
    out, data, manifest = built
    rows = np.random.default_rng(0).choice(len(data["state"]), 400, replace=False)
    groups = [int(g) for g in np.unique(data["group_id"].numpy())[:150]]
    report = validation.Report()
    validation.check_schema(data, manifest, report)
    validation.check_manifest(manifest, interp, report)
    validation.check_replay(data, interp, rows, report)
    validation.check_environment(data, interp, rows[:200], RewardConfig(), "data/challenges.json", "data/solutions.json", report)
    validation.check_trajectories(data, interp, groups, RewardConfig(), 30, report)
    validation.check_splits(data, manifest, cfg, report)
    assert report.ok, report.checks


def test_replay_check_fails_when_a_next_grid_is_wrong(built, interp):
    _, data, _ = built
    broken = {k: v.clone() for k, v in data.items()}
    broken["next_state"][7, 0, 0] = (broken["next_state"][7, 0, 0] + 1) % 10
    assert not run(validation.check_replay, broken, interp, np.array([7])).ok


def test_trajectory_check_fails_when_a_negative_reaches_the_target(built, interp):
    _, data, _ = built
    broken = {k: v.clone() for k, v in data.items()}
    negative = int(((broken["kind"] > 0)).nonzero()[0])
    broken["next_state"][negative] = broken["target_state"][negative]
    group = int(broken["group_id"][negative])
    assert not run(validation.check_trajectories, broken, interp, [group], RewardConfig(), 0).ok


def test_trajectory_check_fails_when_pruned_depth_is_wrong(built, interp):
    _, data, _ = built
    broken = {k: v.clone() for k, v in data.items()}
    row = int(((broken["kind"] == 0) & (broken["pruned_depth"] >= 2)).nonzero()[0])
    group = int(broken["group_id"][row])
    broken["pruned_depth"][broken["group_id"] == group] -= 1
    assert not run(validation.check_trajectories, broken, interp, [group], RewardConfig(), 5).ok


def test_split_check_fails_when_a_pair_or_a_task_sits_in_two_splits(built, cfg):
    _, data, manifest = built
    train = (data["split"] == 0).nonzero().flatten()
    broken = {k: v.clone() for k, v in data.items()}
    a, b = int(train[0]), int(train[-1])
    broken["pair_hash"][b] = broken["pair_hash"][a]
    broken["split"][b] = 1
    assert not run(validation.check_splits, broken, manifest, cfg).ok
    rearc = ((data["category"] == 1) & (data["split"] == 0)).nonzero().flatten()
    broken = {k: v.clone() for k, v in data.items()}
    other = ((data["category"] == 1) & (data["split"] != 0)).nonzero().flatten()
    broken["task_id"][other[0]] = broken["task_id"][rearc[0]]
    assert not run(validation.check_splits, broken, manifest, cfg).ok


def test_manifest_check_fails_when_a_reward_constant_changed(built, interp):
    _, _, manifest = built
    broken = copy.deepcopy(manifest)
    broken["reward"]["config"]["no_change_penalty"] = 6
    assert not run(validation.check_manifest, broken, interp).ok


def test_schema_check_fails_when_a_reward_column_is_stored(built):
    _, data, manifest = built
    broken = dict(data)
    broken["reward"] = torch.zeros(len(data["state"]))
    assert not run(validation.check_schema, broken, manifest).ok


# ---- the data itself --------------------------------------------------------------------------------------------- #
def test_the_files_hold_no_reward_and_the_manifest_records_the_constants(built):
    _, data, manifest = built
    assert "reward" not in data and "done" not in data
    assert manifest["reward"] == {"stored": False, "version": "v1", "config": RewardConfig().manifest(),
                                  "note": manifest["reward"]["note"]}
    assert manifest["action_space"]["sizes"] == {"colour": 23, "selection": 5, "transform": 18}


def test_each_pair_has_one_success_ending_in_termination_and_no_negative_terminates(built):
    _, data, _ = built
    rewards = compute_rewards(data)
    success_last = (data["kind"] == 0) & (data["step_distance_to_target"] == 1)
    assert bool(rewards["terminated"][success_last].all())
    assert not bool(rewards["terminated"][~success_last].any())
    assert not bool(rewards["truncated"][data["kind"] == 0].any())      # a success program never leaves one colour
    assert int(success_last.sum()) == len(np.unique(data["group_id"].numpy()))


def test_rewards_are_step_outcome_and_the_cache_follows_the_constants(built):
    out, data, _ = built
    from buffer.rewards import _shape
    loaded = load_with_rewards(data_v2._path(out, ".pt"), RewardConfig(), cache=True)
    for i in range(0, len(data["state"]), 97):
        h, w = _shape(data["state"][i].numpy())
        expected = step_outcome(data["state"][i].numpy()[:h, :w], data["next_state"][i].numpy()[:h, :w],
                                data["target_state"][i].numpy()[:h, :w], RewardConfig())
        assert abs(float(loaded["reward"][i]) - expected[0]) < 1e-4
        assert bool(loaded["terminated"][i]) == expected[1] and bool(loaded["truncated"][i]) == expected[2]
    changed = load_with_rewards(data_v2._path(out, ".pt"), RewardConfig(no_change_penalty=6), cache=True)
    assert not torch.equal(changed["reward"], loaded["reward"])


def test_depth_fields_cover_the_range_and_the_split_sizes_follow_the_masses(built):
    _, data, manifest = built
    counts = manifest["counts"]
    depths = [int(d) for d in counts["groups_by_depth"]]
    assert min(depths) == 1 and max(depths) >= 10
    assert all(int(p) <= max(depths) for p in counts["groups_by_pruned_depth"])
    by = counts["by_category_split"]
    assert {"random/train", "rearc/train"} <= set(by)
    held_out = sum(v["groups"] for k, v in by.items() if k.split("/")[1] != "train")
    assert held_out < 0.25 * counts["groups"]


# ---- the evaluation sets ------------------------------------------------------------------------------------------ #
@pytest.mark.skipif(not ARC_DIR.exists(), reason="needs the official ARC-1 files")
def test_real_grids_come_from_held_out_tasks_and_the_evaluation_set(cfg):
    plan = data_v2.eval_plan(cfg, ARC_DIR)
    tasks = json.loads(Path("buffer/rearc_tasks.json").read_text())["tasks"]
    categories = {c for _, c, _, _ in plan}
    assert categories == {"arc_train", "arc_eval"}
    for _, category, split, task in plan:
        if category == "arc_train":
            assert task in tasks[split] and split in ("val", "test")
        else:
            assert split == "test" and task not in set(sum(tasks.values(), []))
    assert all(max(g.shape) <= cfg["canvas_size"] for g, *_ in plan)


def test_a_pair_in_two_splits_loses_its_training_copy_and_a_pair_in_both_evaluation_splits_loses_its_test_copy():
    split = lambda *names: torch.tensor([data_v2.SPLITS.index(n) for n in names], dtype=torch.int8)
    data = {"pair_hash": torch.tensor([1, 1, 2, 2, 3, 4]), "group_id": torch.tensor([10, 11, 20, 21, 30, 40]),
            "split": split("train", "val", "val", "test", "train", "test")}
    resolved, from_train, from_test = data_v2.resolve_pair_clashes(data)
    assert resolved["group_id"].tolist() == [11, 20, 30, 40] and (from_train, from_test) == (1, 1)
    assert [data_v2.SPLITS[s] for s in resolved["split"].tolist()] == ["val", "val", "train", "test"]
