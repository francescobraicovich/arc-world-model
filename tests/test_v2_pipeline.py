"""Data v2 end to end in this repository: the loader, the stored split, the encoder without statistics, the holistic
embedding, supervision off, the snapshots, and the per-category evaluation. `pytest tests/` (CPU).

They need the 200,000-row v2 slice (`data/v2_slice.pt` and its `.manifest.json`, made by arc3's
`python -m buffer.data_v2 generate`; see docs/PLAN.md of arc3, step 3) and skip without it. A small file with whole
groups of every category and split is cut from it once per run.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.dreamer.actions import NUM_S, NUM_T  # noqa: E402
from src.dreamer.config import load_config  # noqa: E402
from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402
from src.dreamer.data.holdout import apply_holdout, triple_ids  # noqa: E402
from src.dreamer.evaluation import (CATEGORIES, ratio_interval, score_rollout_set, score_set, select,  # noqa: E402
                                    success_episodes, triple_class)
from src.dreamer.inference import CopyModel  # noqa: E402
from src.dreamer.nn.encoding import encode_grid  # noqa: E402
from src.dreamer.nn.state_encoder import StateEncoder  # noqa: E402
from src.dreamer.stages.world_model import WorldModelStage  # noqa: E402
from src.dreamer.trainer import train  # noqa: E402

SLICE = REPO / "data" / "v2_slice.pt"
ARC3 = REPO / "arc3"
pytestmark = pytest.mark.skipif(not SLICE.exists(), reason=f"{SLICE} not found")

CELLS = REPO / "configs" / "laptop_scale"


@pytest.fixture(scope="module")
def v2(tmp_path_factory):
    work = tmp_path_factory.mktemp("v2")
    full = torch.load(SLICE, weights_only=True)
    rng = np.random.default_rng(0)
    keep = []
    for category in (0, 1):
        for split, groups in ((0, 120), (1, 40), (2, 20)):
            ids = np.unique(full["group_id"][(full["category"] == category) & (full["split"] == split)].numpy())
            keep.append(np.isin(full["group_id"].numpy(), rng.choice(ids, size=min(groups, len(ids)), replace=False)))
    mask = torch.from_numpy(np.logical_or.reduce(keep))
    path = work / "mini.pt"
    torch.save({key: value[mask] for key, value in full.items()}, path)
    shutil.copy(SLICE.with_suffix(".manifest.json"), work / "mini.manifest.json")
    config = load_config(CELLS / "v2_supervised_compositional.yaml")
    config.update(buffer_path=str(path), split_dir=str(work / "splits"), checkpoint_dir=str(work / "run"),
                  num_workers=0, batch_size=64, num_epochs=1)
    dataset = ReplayBufferDataset(path)
    train_subset, val_subset, info = split_dataset(dataset, str(path), 0, 0.2, config["split_dir"])
    train_subset, val_subset, val_comp = apply_holdout(train_subset, val_subset, config, info)
    return {"path": path, "config": config, "dataset": dataset, "train": train_subset, "val": val_subset,
            "val_comp": val_comp, "info": info, "work": work}


def batch_of(dataset, indices):
    return {key: value[indices].long() if key != "step_distance_to_target" else value[indices].float()
            for key, value in dataset.data.items() if torch.is_tensor(value)}


# ---- the loader and the stored split -------------------------------------------------------------------------------- #
def test_the_loader_recognises_v2_and_does_not_renumber_selections(v2):
    dataset = v2["dataset"]
    assert dataset.is_v2
    assert int(dataset.data["action_selection"].max()) == NUM_S - 1


def test_the_loader_refuses_an_action_or_colour_out_of_range(v2, tmp_path):
    for field, value in (("action_colour", 23), ("action_transform", 18), ("colour", 12), ("colour", -1)):
        data = {key: value_.clone() for key, value_ in v2["dataset"].data.items()}
        data[field][5] = value
        path = tmp_path / f"bad_{field}_{value}.pt"
        torch.save(data, path)
        shutil.copy(v2["path"].with_suffix(".manifest.json"), path.with_suffix(".manifest.json"))
        with pytest.raises(ValueError, match=field):
            ReplayBufferDataset(path)


def test_the_loader_refuses_a_manifest_with_another_action_space(v2, tmp_path):
    manifest = json.loads(v2["path"].with_suffix(".manifest.json").read_text())
    manifest["action_space"]["functions"]["transform"][0][0] = "something_else"
    path = tmp_path / "other.pt"
    shutil.copy(v2["path"], path)
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="action space"):
        ReplayBufferDataset(path)


def test_the_split_is_the_stored_one_and_shares_no_pair_or_task(v2):
    data = v2["dataset"].data
    split = data["split"]
    assert v2["info"]["format"] == "v2"
    assert set(v2["train"].indices) <= set((split == 0).nonzero().squeeze(1).tolist())
    assert set(v2["val"].indices) | set(v2["val_comp"].indices) == set((split == 1).nonzero().squeeze(1).tolist())
    train_pairs = set(data["pair_hash"][split == 0].tolist())
    assert not train_pairs & set(data["pair_hash"][split != 0].tolist())
    rearc = data["category"] == 1
    assert not set(data["task_id"][rearc & (split == 0)].tolist()) & set(data["task_id"][rearc & (split != 0)].tolist())


def test_the_fingerprint_changes_when_the_split_does(v2):
    dataset = ReplayBufferDataset(v2["path"])
    split = dataset.data["split"].clone()
    group = dataset.data["group_id"] == dataset.data["group_id"][0]       # a whole group moves, or its pair would be in two splits
    split[group] = 2 if int(split[0]) != 2 else 0
    dataset.data["split"] = split
    _, _, info = split_dataset(dataset, str(v2["path"]), 0, 0.2, v2["config"]["split_dir"])
    assert info["target_state_sha256"] != v2["info"]["target_state_sha256"]


def test_a_pair_in_two_splits_is_refused(v2):
    dataset = ReplayBufferDataset(v2["path"])
    data = dataset.data
    train_row = int((data["split"] == 0).nonzero()[0])
    val_row = int((data["split"] == 1).nonzero()[0])
    data["pair_hash"] = data["pair_hash"].clone()
    data["pair_hash"][val_row] = data["pair_hash"][train_row]
    with pytest.raises(AssertionError, match="pair"):
        split_dataset(dataset, str(v2["path"]), 0, 0.2, v2["config"]["split_dir"])


# ---- statistics off ------------------------------------------------------------------------------------------------- #
def test_an_encoder_without_statistics_runs_on_a_v2_batch_and_one_with_them_asks_for_them(v2):
    batch = batch_of(v2["dataset"], list(range(8)))
    assert "shape_h" not in batch
    off = StateEncoder((10, 10), 1, 64, {"depth": 1, "heads": 2, "mlp_dim": 64, "transformer_dim": 32,
                                          "colors_vocab_size": 12, "use_grid_statistics": False})
    tokens, mask = encode_grid(off, batch, "cpu", return_tokens=True)
    assert off.num_prefix_tokens == 1 and tokens.shape[1] == 1 + 100
    on = StateEncoder((10, 10), 1, 64, {"depth": 1, "heads": 2, "mlp_dim": 64, "transformer_dim": 32,
                                         "colors_vocab_size": 12, "use_grid_statistics": True})
    with pytest.raises(KeyError):
        encode_grid(on, batch, "cpu")
    with pytest.raises(ValueError, match="statistics"):
        on(batch["state"])


# ---- the holistic embedding and supervision off ------------------------------------------------------------------- #
def make_stage(v2, cell):
    config = load_config(CELLS / f"v2_{cell}.yaml")
    config.update({key: v2["config"][key] for key in ("buffer_path", "split_dir", "checkpoint_dir")})
    return WorldModelStage(config, torch.device("cpu"), v2["train"], v2["info"])


def test_holistic_embedding_is_one_row_per_whole_action_cut_into_the_three_head_inputs(v2):
    stage = make_stage(v2, "supervised_holistic")
    assert "colour_embedder" not in stage.modules
    table = stage.modules["action_embedder"].weight
    assert tuple(table.shape) == (23 * 5 * 18, 96)
    stage.modules["action_embedder"].eval()
    batch = batch_of(v2["dataset"], list(range(40)))
    ids = triple_ids(batch, NUM_S, NUM_T)
    parts = {which: stage.embed_action(which, batch) for which in ("color", "selection", "transform")}
    assert all(part.shape == (40, 32) for part in parts.values())
    joined = torch.cat([parts["color"], parts["selection"], parts["transform"]], dim=1)
    assert torch.equal(joined, table[ids])
    same = (ids[:, None] == ids[None, :]) & ~torch.eye(40, dtype=torch.bool)
    if same.any():
        a, b = same.nonzero()[0].tolist()
        assert torch.equal(joined[a], joined[b])


@pytest.mark.skipif(not ARC3.exists(), reason="needs the arc3 checkout next to this repository")
def test_rewards_are_computed_from_the_stored_grids_cached_and_batchable(v2):
    plain = ReplayBufferDataset(v2["path"])
    assert "reward" not in plain.data and "done" not in plain.data
    dataset = ReplayBufferDataset(v2["path"], rewards=True, arc3=str(ARC3))
    assert {"reward", "terminated", "truncated", "done"} <= set(dataset.data)
    assert len(dataset.data["reward"]) == len(dataset) and dataset.data["reward"].dtype == torch.float32
    assert torch.equal(dataset.data["done"], (dataset.data["terminated"] | dataset.data["truncated"]).float())
    sys.path.insert(0, str(ARC3))
    from reward import RewardConfig, step_outcome
    from buffer.rewards import _shape
    for i in range(0, len(dataset), max(1, len(dataset) // 25)):
        s, n, t = (dataset.data[k][i].numpy() for k in ("state", "next_state", "target_state"))
        (h, w), (th, tw) = _shape(s), _shape(t)
        reward, terminated, truncated = step_outcome(s[:h, :w], n[:h, :w], t[:th, :tw], RewardConfig())
        assert dataset.data["reward"][i].item() == pytest.approx(reward, rel=1e-5, abs=1e-5)
        assert bool(dataset.data["terminated"][i]) == bool(terminated) and bool(dataset.data["truncated"][i]) == bool(truncated)
    assert (v2["path"].with_name(v2["path"].stem + ".rewards.pt")).exists()          # cached beside the data
    sample = dataset[0]
    assert sample["reward"].dtype == torch.float32 and sample["done"].dtype == torch.float32
    assert reward_statistics_of(dataset)[1] > 0


def reward_statistics_of(dataset):
    from src.dreamer.data.buffer import reward_statistics
    return reward_statistics(torch.utils.data.Subset(dataset, list(range(len(dataset)))))


def tiny_run(v2, cell, name, **overrides):
    """One epoch on the mini data with a very small network; returns the saved optimizer state."""
    config = load_config(CELLS / f"v2_{cell}.yaml")
    config.update({key: v2["config"][key] for key in ("buffer_path", "split_dir")})
    config.update(num_workers=0, batch_size=64, num_epochs=1, latent_dim=32, checkpoint_dir=str(v2["work"] / name),
                  holdout={"fraction": 0.1, "seed": 0}, snapshot_rows=[], load_rewards=ARC3.exists(),
                  arc3_path=str(ARC3), **overrides)                              # rewards ride along in every batch
    config["encoder_params"] = {**config["encoder_params"], "depth": 1, "heads": 2, "mlp_dim": 64, "transformer_dim": 32}
    config["world_model"] = {key: {**value, "depth": 1, "heads": 2, "mlp_dim": 64} for key, value in config["world_model"].items()
                             if isinstance(value, dict)}
    train(config, WorldModelStage)
    return torch.load(Path(config["checkpoint_dir"]) / "best_model_world_model.pth", weights_only=False)["optimizer"]


def test_the_holistic_table_takes_an_init_scale_from_the_config(v2):
    config = load_config(CELLS / "v2_supervised_holistic.yaml")
    config.update({key: v2["config"][key] for key in ("buffer_path", "split_dir", "checkpoint_dir")})
    default = WorldModelStage(config, torch.device("cpu"), v2["train"], v2["info"]).modules["action_embedder"].weight
    assert float(default.std()) == pytest.approx(1 / 32 ** 0.5, rel=0.05)
    config["holistic_init_std"] = 1.0
    wide = WorldModelStage(config, torch.device("cpu"), v2["train"], v2["info"]).modules["action_embedder"].weight
    assert float(wide.std()) == pytest.approx(1.0, rel=0.05)


@pytest.mark.parametrize("cell,tables", [("supervised_holistic", 1), ("supervised_compositional", 3)])
def test_the_action_tables_take_their_own_learning_rate_from_the_config(v2, cell, tables):
    state = tiny_run(v2, cell, f"table_lr_{cell}", action_table_lr_multiplier=10.0)
    rest, table = state["param_groups"]
    assert table["initial_lr"] == pytest.approx(10 * rest["initial_lr"])
    assert len(table["params"]) == tables                                       # the tables alone, one tensor each
    plain = tiny_run(v2, cell, f"plain_lr_{cell}")
    assert len(plain["param_groups"]) == 1                                      # the default path is untouched


def test_a_run_with_a_row_budget_stops_there_and_anneals_to_zero_over_those_steps(v2):
    tiny_run(v2, "supervised_compositional", "row_budget", train_rows=200,
             scheduler={"name": "warmup_cosine", "warmup_steps": 1})
    run = v2["work"] / "row_budget"
    last = torch.load(run / "last.pth", weights_only=False)
    assert last["rows_seen"] == 256 and last["epoch"] == 1                      # 200 rows, whole batches of 64
    scheduler = torch.load(run / "best_model_world_model.pth", weights_only=False)["scheduler"]
    assert scheduler["last_epoch"] == 4                                         # four steps, not a whole epoch
    assert scheduler["_last_lr"] == [pytest.approx(0.0, abs=1e-12)]             # the schedule ends at zero


def test_compositional_embedding_has_one_small_table_per_factor(v2):
    stage = make_stage(v2, "supervised_compositional")
    sizes = {name: tuple(stage.modules[name].weight.shape) for name in
             ("colour_embedder", "selection_embedder", "transform_embedder")}
    assert sizes == {"colour_embedder": (23, 32), "selection_embedder": (5, 32), "transform_embedder": (18, 32)}
    assert "action_embedder" not in stage.modules


@pytest.mark.parametrize("cell,weight", [("unsupervised_compositional", 0.0), ("unsupervised_holistic", 0.0),
                                         ("supervised_holistic", 1.0)])
def test_supervision_off_leaves_only_the_grid_loss_and_the_chain_still_carries_gradient(v2, cell, weight):
    stage = make_stage(v2, cell)
    assert stage.weights["color"] == stage.weights["mask"] == weight and stage.weights["next_state"] == 1.0
    stage.training = True
    for module in stage.modules.values():
        module.train()
    batch = batch_of(v2["dataset"], v2["train"].indices[:32])
    output = stage.forward(batch)
    if weight == 0.0:
        assert output.loss.item() == pytest.approx(output.metrics["next_state_loss"], rel=1e-5)
    output.loss.backward()
    colour_head = [p for p in stage.modules["color_head"].parameters() if p.grad is not None]
    assert colour_head and sum(float(p.grad.abs().sum()) for p in colour_head) > 0
    assert "color_accuracy" in output.metrics                      # still logged, to show the colour head's drift


# ---- training: snapshots by rows seen ---------------------------------------------------------------------------- #
def test_a_run_writes_snapshots_at_the_requested_rows_and_a_last_checkpoint(v2):
    config = dict(v2["config"])
    config.update(snapshot_rows=[500, 1500], checkpoint_dir=str(v2["work"] / "snap_run"), num_epochs=1,
                  num_workers=0, batch_size=64, latent_dim=32, holdout={"fraction": 0.1, "seed": 0})
    config["encoder_params"] = {**config["encoder_params"], "depth": 1, "heads": 2, "mlp_dim": 64, "transformer_dim": 32}
    config["world_model"] = {key: {**value, "depth": 1, "heads": 2, "mlp_dim": 64} for key, value in config["world_model"].items()
                             if isinstance(value, dict)}
    train(config, WorldModelStage)
    run = Path(config["checkpoint_dir"])
    for name, at in (("snapshot_rows500.pth", 500), ("snapshot_rows1500.pth", 1500)):
        saved = torch.load(run / name, weights_only=False)
        assert at <= saved["rows_seen"] < at + 64 and "optimizer" not in saved
    assert torch.load(run / "last.pth", weights_only=False)["rows_seen"] == len(v2["train"])


# ---- the evaluation -------------------------------------------------------------------------------------------------- #
class DslModel:
    """A perfect world model: runs the real DSL. Anything the evaluation reports below 1.0 for it is a bug there."""
    name = "dsl"

    def __init__(self):
        from src.dreamer.search.interpreter import load_dsl, pad10
        self.run, self.pad = load_dsl(str(ARC3))[0], pad10

    def predict_all(self, batch):
        out = torch.empty(len(batch["state"]), 100, dtype=torch.long)
        for i in range(len(out)):
            action = tuple(int(batch[key][i]) for key in ("action_colour", "action_selection", "action_transform"))
            result = self.run(action, batch["state"][i].numpy())
            assert result is not None
            out[i] = self.pad(result).view(-1)
        return {"grid": out}


needs_arc3 = pytest.mark.skipif(not ARC3.exists(), reason="needs the arc3 checkout next to this repository")


def seen_and_heldout(v2):
    data = v2["dataset"].data
    seen = set(triple_ids(data, NUM_S, NUM_T)[v2["train"].indices].tolist())
    heldout = set(json.loads(Path(v2["info"]["holdout_file"]).read_text())["heldout_triples"])
    return seen, heldout


def test_success_episodes_are_whole_programs_that_end_at_the_target(v2):
    data = v2["dataset"].data
    episodes = success_episodes(data, list(range(len(data["state"]))))
    assert len(episodes) == len(np.unique(data["group_id"].numpy()))
    for episode in episodes[:200]:
        for a, b in zip(episode[:-1], episode[1:]):
            assert torch.equal(data["next_state"][a], data["state"][b])
        assert torch.equal(data["next_state"][episode[-1]], data["target_state"][episode[-1]])


def test_triple_classes_partition_the_rows_and_a_held_out_triple_is_never_seen(v2):
    data = v2["dataset"].data
    seen, heldout = seen_and_heldout(v2)
    assert not seen & heldout
    indices = select(data, "random", "val")
    cls = triple_class(data, indices, seen, heldout)
    ids = triple_ids({k: data[k][indices] for k in ("action_colour", "action_selection", "action_transform")}, NUM_S, NUM_T)
    assert set(np.unique(cls).tolist()) <= {0, 1, 2}
    assert all(int(i) in heldout for i in ids[cls == 1]) and all(int(i) in seen for i in ids[cls == 0])


def test_the_interval_contains_the_point_and_collapses_when_everything_is_right():
    groups = np.repeat(np.arange(50), 4)
    point, low, high = ratio_interval(np.ones(200), np.ones(200), groups)
    assert (point, low, high) == (1.0, 1.0, 1.0)
    correct = np.random.default_rng(0).integers(0, 2, 200)
    point, low, high = ratio_interval(correct, np.ones(200), groups)
    assert low <= point <= high and high - low > 0
    assert ratio_interval(np.zeros(4), np.zeros(4), np.arange(4)) == (None, None, None)


def test_the_copy_baseline_scores_nothing_on_changing_rows_and_everything_on_no_ops(v2):
    data = v2["dataset"].data
    seen, heldout = seen_and_heldout(v2)
    table = score_set(CopyModel(), data, select(data, "random", "val"), seen, heldout, True, resamples=0)
    assert table["seen"]["changing"]["exact_match"] == 0.0
    assert table["seen"]["changing"]["changed_accuracy"] == 0.0
    assert table["seen"]["all"]["exact_match"] == pytest.approx(table["seen"]["all"]["noop_share"])


@needs_arc3
def test_a_model_that_runs_the_dsl_scores_one_everywhere_including_rollouts_of_ten_steps(v2):
    data = v2["dataset"].data
    seen, heldout = seen_and_heldout(v2)
    model = DslModel()
    for category in CATEGORIES[:2]:
        indices = select(data, category, "val")
        table = score_set(model, data, indices, seen, heldout, True, resamples=0)
        for triple in ("seen", "heldout"):
            for rows_ in ("all", "changing", "success", "negative"):
                summary = table[triple][rows_]
                assert summary["n"] == 0 or summary["exact_match"] == 1.0, (category, triple, rows_, summary)
        rolled = score_rollout_set(model, data, indices, seen, True, 10, resamples=0)
        for which in ("seen", "any"):
            curve = [x for x in rolled[which]["exact_by_horizon"] if x is not None]
            assert curve and all(x == 1.0 for x in curve)
            assert rolled[which]["n_by_horizon"][0] > rolled[which]["n_by_horizon"][9] > 0   # shorter programs drop out
        assert rolled["seen"]["n_by_horizon"][9] <= rolled["any"]["n_by_horizon"][9]


def test_a_model_that_never_changes_the_grid_fails_every_rollout_beyond_the_trivial_ones(v2):
    data = v2["dataset"].data
    seen, _ = seen_and_heldout(v2)
    rolled = score_rollout_set(CopyModel(), data, select(data, "random", "val"), seen, False, 10, resamples=0)
    assert set(rolled) == {"seen"}                                   # holistic runs have no 'any' table
    assert max(x for x in rolled["seen"]["exact_by_horizon"] if x is not None) < 0.1


# ---- the reward head (step 7) --------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def with_rewards(v2):
    if not ARC3.exists():
        pytest.skip("needs the arc3 checkout next to this repository")
    config = load_config(CELLS / "v2_reward_head.yaml")
    config.update({key: v2["config"][key] for key in ("buffer_path", "split_dir")}, checkpoint_dir=str(v2["work"] / "reward"),
                  num_workers=0, batch_size=32, num_epochs=1, latent_dim=32, arc3_path=str(ARC3), snapshot_rows=[])
    config["encoder_params"] = {**config["encoder_params"], "depth": 1, "heads": 2, "mlp_dim": 64, "transformer_dim": 32}
    config["world_model"] = {key: {**value, "depth": 1, "heads": 2, "mlp_dim": 64} for key, value in config["world_model"].items()
                             if isinstance(value, dict)}
    config["reward_head"] = {"enabled": True, "depth": 1, "heads": 2, "mlp_dim": 64, "dropout": 0.0}
    dataset = ReplayBufferDataset(config["buffer_path"], rewards=True, arc3=str(ARC3))
    train_subset, val_subset, info = split_dataset(dataset, config["buffer_path"], 0, 0.2, config["split_dir"])
    train_subset, val_subset, _ = apply_holdout(train_subset, val_subset, config, info)
    stage = WorldModelStage(config, torch.device("cpu"), train_subset, info)
    return {"config": config, "dataset": dataset, "train": train_subset, "stage": stage}


def reward_batch(with_rewards, count=24):
    batch = batch_of(with_rewards["dataset"], with_rewards["train"].indices[:count])
    batch["reward"] = batch["reward"].float()
    return batch


def test_the_reward_head_is_added_after_the_world_model_modules_and_stores_the_training_statistics(with_rewards, v2):
    stage = with_rewards["stage"]
    assert stage.predicts_reward and {"target_block", "reward_head"} <= set(stage.modules)
    assert list(stage.modules)[-2:] == ["target_block", "reward_head"]          # built last: the others keep their draws
    rewards = with_rewards["dataset"].data["reward"][with_rewards["train"].indices]
    assert float(stage.modules["reward_head"].mean) == pytest.approx(float(rewards.mean()), rel=1e-5)
    assert float(stage.modules["reward_head"].std) == pytest.approx(float(rewards.std()), rel=1e-5)
    plain = make_stage(v2, "supervised_compositional")
    assert not plain.predicts_reward and "reward_head" not in plain.modules


def test_the_reward_loss_trains_the_target_block_and_the_head_but_not_the_grid_heads(with_rewards):
    stage = with_rewards["stage"]
    stage.training = True
    for module in stage.modules.values():
        module.train()
    stage.weights = {"color": 0.0, "mask": 0.0, "next_state": 0.0, "reward": 1.0}       # only the reward loss
    batch = reward_batch(with_rewards)
    output = stage.forward(batch)
    assert {"reward_loss", "reward_error"} <= set(output.metrics)
    for module in stage.modules.values():
        module.zero_grad()
    output.loss.backward()

    def gradient(name):
        return sum(float(p.grad.abs().sum()) for p in stage.modules[name].parameters() if p.grad is not None)
    assert gradient("reward_head") > 0 and gradient("target_block") > 0
    assert gradient("state_encoder") > 0                                  # through the target's encoding only
    assert gradient("next_state_head") == 0 and gradient("color_head") == 0 and gradient("mask_head") == 0


def test_outside_training_the_predicted_reward_is_differentiable_in_the_action(with_rewards):
    stage = with_rewards["stage"]
    stage.training = False
    for module in stage.modules.values():
        module.eval()
    batch = reward_batch(with_rewards, 8)
    out = stage.predict(batch)
    assert out["reward"].shape == (8,)
    for module in stage.modules.values():
        module.zero_grad()
    out["reward"].sum().backward()
    tables = ("colour_embedder", "selection_embedder", "transform_embedder")
    assert all(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in stage.modules[name].parameters())
               for name in tables)


def test_the_reward_head_needs_the_target_and_a_batch_without_one_still_predicts_the_grid(with_rewards):
    stage = with_rewards["stage"]
    stage.training = False
    for module in stage.modules.values():
        module.eval()
    batch = reward_batch(with_rewards, 8)
    batch.pop("target_state")
    assert "reward" not in stage.predict(batch) and "next_state_logits" in stage.predict(batch)


def test_a_run_with_the_reward_head_trains_and_reports_the_reward_error(with_rewards, v2):
    from src.dreamer.trainer import train as train_run
    config = dict(with_rewards["config"])
    config["checkpoint_dir"] = str(v2["work"] / "reward_run")
    metrics = train_run(config, WorldModelStage)
    assert metrics["train_reward_loss"] > 0 and metrics["val_reward_error"] > 0
    assert (v2["work"] / "reward_run" / "best_model_world_model.pth").exists()


def test_every_row_has_exactly_one_outcome_and_a_solved_row_ends_at_the_target(with_rewards):
    from src.dreamer.evaluation import OUTCOMES, outcome_class
    data = with_rewards["dataset"].data
    indices = list(range(len(with_rewards["dataset"])))
    outcome = outcome_class(data, indices)
    assert set(outcome.tolist()) <= set(range(len(OUTCOMES)))
    solved = outcome == OUTCOMES.index("solved")
    assert solved.any() and (data["next_state"][solved.nonzero()[0]] == data["target_state"][solved.nonzero()[0]]).all()
    noop = outcome == OUTCOMES.index("no_op")
    assert (data["state"][noop.nonzero()[0]] == data["next_state"][noop.nonzero()[0]]).all()
