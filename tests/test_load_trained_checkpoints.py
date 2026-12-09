"""Trained networks must load from the run directory they are found in, under every spelling a
config or a stage has had. The module keys of a checkpoint are what a rename of a module
attribute would break, so the local checkpoints are fingerprinted weight for weight.

The local checkpoints (runs/small/*_seed0) are untracked;
their tests skip when a folder is absent. The synthetic round trip below needs nothing but
configs/laptop_scale and always runs.
"""
import hashlib
import os
import shutil
import sys
import types
from pathlib import Path

os.environ.setdefault("DREAMER_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pytest  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.dreamer import stages  # noqa: E402
from src.dreamer.checkpoint import save_checkpoint  # noqa: E402
from src.dreamer.config import apply_overrides, load_config, rename_legacy_keys  # noqa: E402
from src.dreamer.inference import TrainedModel  # noqa: E402
from src.dreamer.stages import STAGES  # noqa: E402
from src.dreamer.trainer import build_optimizer  # noqa: E402

CPU = torch.device("cpu")
NOT_WEIGHTS = {"config", "split", "git_sha", "epoch", "metrics", "optimizer", "scheduler"}

# Recorded on 2026-10-27 with the loader before run-directory-relative loading existed:
# sha256 over the sorted (module, key, dtype, shape, bytes) of every weight in the file.
# `loads` is False for a checkpoint written by an older architecture: only its file contents are checked.
LOCAL_CHECKPOINTS = [
    ("runs/small/chain_seed0", "e6d8b948a83afaf1d07dd7b5dfcf3af583d9aac0050c0de820efdec202522e16", True),
    ("runs/small/flat_seed0", "96673eaace434336357b09a30247ea7a00c44c83fcdaa121c1c3bd0e35f01cfb", True),
    ("runs/small/cnn_seed0", "fa171d0ff8316b63a8c99ef354a8a185a9d6c2fcde2f030ed87423c76ef1eb71", True),
]


def fingerprint(state_dicts):
    """sha256 over the sorted tensors of {module name: state dict}."""
    digest = hashlib.sha256()
    for name in sorted(state_dicts):
        for key, tensor in sorted(state_dicts[name].items()):
            digest.update(f"{name}/{key}/{tensor.dtype}/{tuple(tensor.shape)}".encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def padded_grids(config):
    """The only thing a world-model stage reads from its training data is the padding check."""
    height, width = config["encoder_params"]["image_size"]
    grid = torch.zeros(2, height, width)
    return types.SimpleNamespace(dataset=types.SimpleNamespace(
        data={"state": grid, "next_state": grid.clone(), "selection_mask": grid.clone()}))


def loaded_weights(run_dir):
    """Build the network of `run_dir` with strict state-dict loading and return its weights."""
    model = TrainedModel(run_dir, CPU)
    model.build(padded_grids(model.config), {})
    return {name: module.state_dict() for name, module in model.stage.modules.items()}


@pytest.mark.parametrize("run, expected, loads", LOCAL_CHECKPOINTS)
def test_local_checkpoint_matches_its_recorded_fingerprint(run, expected, loads, tmp_path, monkeypatch):
    source = REPO / run
    if not source.exists():
        pytest.skip(f"{source} not found")
    moved = tmp_path / "moved" / "renamed_run"
    shutil.copytree(source, moved)
    # From here the checkpoint_dir stored in config.yaml names a folder that does not exist.
    monkeypatch.chdir(tmp_path)
    model = TrainedModel(moved, CPU)
    checkpoint = torch.load(moved / model.stage_class.checkpoint_name, map_location="cpu", weights_only=False)
    assert fingerprint({name: checkpoint[name] for name in checkpoint if name not in NOT_WEIGHTS}) == expected
    if loads:
        assert fingerprint(loaded_weights(moved)) == expected


def synthetic_run(directory, arm, seed, variational=False, stored_checkpoint_dir="runs/does_not_exist"):
    """A randomly initialised small network, saved the way the trainer saves it."""
    config = load_config(REPO / "configs" / "laptop_scale" / f"{arm}.yaml")
    config["checkpoint_dir"] = stored_checkpoint_dir
    if variational:
        config["action_vae"] = {"enabled": True, "kl_weight": 0.02, "warmup_steps": 10, "logvar_init": -4.0}
    torch.manual_seed(seed)
    stage = STAGES[config["stage"]](config, CPU, padded_grids(config), {})
    directory.mkdir(parents=True)
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    save_checkpoint(directory / stage.checkpoint_name, stage.modules, config, {}, epoch=3)
    return {name: module.state_dict() for name, module in stage.modules.items()}


def assert_equal_weights(loaded, saved):
    assert sorted(loaded) == sorted(saved)
    for name in saved:
        assert sorted(loaded[name]) == sorted(saved[name]), name
        for key in saved[name]:
            assert torch.equal(loaded[name][key], saved[name][key]), f"{name}.{key}"


@pytest.mark.parametrize("arm, variational", [("chain", False), ("flat", False), ("cnn", False), ("chain", True)])
def test_a_saved_run_loads_from_the_directory_it_is_in(tmp_path, arm, variational):
    saved = synthetic_run(tmp_path / "moved" / "renamed_run", arm, seed=1, variational=variational)
    if variational:
        assert any(key.startswith("mu_head") for key in saved["colour_embedder"])
    assert_equal_weights(loaded_weights(tmp_path / "moved" / "renamed_run"), saved)


def test_the_run_directory_wins_over_the_directory_stored_in_the_config(tmp_path):
    other = synthetic_run(tmp_path / "other", "chain", seed=2)
    saved = synthetic_run(tmp_path / "run", "chain", seed=1, stored_checkpoint_dir=str(tmp_path / "other"))
    loaded = loaded_weights(tmp_path / "run")
    assert_equal_weights(loaded, saved)
    assert not torch.equal(loaded["color_head"]["to_color.weight"], other["color_head"]["to_color.weight"])


def test_a_run_directory_without_a_checkpoint_falls_back_to_the_stored_directory(tmp_path):
    saved = synthetic_run(tmp_path / "recorded", "chain", seed=1)
    (tmp_path / "copy").mkdir()
    config = yaml.safe_load((tmp_path / "recorded" / "config.yaml").read_text())
    config["checkpoint_dir"] = str(tmp_path / "recorded")
    (tmp_path / "copy" / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    assert_equal_weights(loaded_weights(tmp_path / "copy"), saved)


def test_an_old_spelling_of_a_stage_id_resolves_to_the_current_stage(tmp_path, monkeypatch):
    saved = synthetic_run(tmp_path / "run", "chain", seed=1)
    config = yaml.safe_load((tmp_path / "run" / "config.yaml").read_text())
    config["stage"] = "world_model_before_renaming"
    (tmp_path / "run" / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    monkeypatch.setitem(stages.STAGE_ALIASES, "world_model_before_renaming", "world_model")
    assert_equal_weights(loaded_weights(tmp_path / "run"), saved)


def test_old_config_keys_are_rewritten_and_both_spellings_are_refused_together():
    old = {"optimizer": {"name": "adamw", "lr": 0.1}, "amp": True, "device_data": True}
    assert rename_legacy_keys(old) == {"optimizer": {"name": "adamw", "learning_rate": 0.1},
                                       "automatic_mixed_precision": True, "data_on_device": True}
    current = {"optimizer": {"name": "adamw", "learning_rate": 0.1}, "amp": True, "data_on_device": True}
    with pytest.raises(ValueError, match="device_data|amp"):
        rename_legacy_keys({**current, "device_data": True})


def test_set_accepts_the_old_spelling_of_a_key_the_config_already_spells_the_new_way():
    config = {"optimizer": {"name": "adamw", "learning_rate": 0.1}, "automatic_mixed_precision": False}
    apply_overrides(config, ["optimizer.lr=0.5", "amp=true"])
    assert config == {"optimizer": {"name": "adamw", "learning_rate": 0.5}, "automatic_mixed_precision": True}
    spelled_old = {"optimizer": {"name": "adamw", "lr": 0.1}}
    apply_overrides(spelled_old, ["optimizer.lr=0.5"])
    assert spelled_old == {"optimizer": {"name": "adamw", "lr": 0.5}}


def test_build_optimizer_reads_the_learning_rate_under_either_name():
    parameters = [torch.nn.Parameter(torch.zeros(1))]
    for spelling in ("lr", "learning_rate"):
        optimizer = build_optimizer({"name": "adamw", spelling: 0.25}, parameters)
        assert optimizer.param_groups[0]["lr"] == 0.25
