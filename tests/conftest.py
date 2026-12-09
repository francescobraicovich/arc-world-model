"""Shared fixtures of the training-code tests, and the one place the repository root joins the import path.

The `small` fixture needs the training buffer (data/rb_mixed20000010_default.pt, see
configs/base.yaml for how to regenerate it); the test modules that use it skip without it.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("DREAMER_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pytest  # noqa: E402
import torch  # noqa: E402

from src.dreamer.config import load_config  # noqa: E402
from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402

BUFFER = REPO / "data" / "rb_mixed20000010_default.pt"
ROWS = 3000


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A 3000-row slice of the real buffer, its config, split and holdout."""
    workdir = tmp_path_factory.mktemp("small")
    full = torch.load(BUFFER, map_location="cpu", weights_only=True)
    path = workdir / "small.pt"
    torch.save({key: value[:ROWS] for key, value in full.items()}, path)
    config = load_config(REPO / "configs" / "laptop_scale" / "chain.yaml")
    config.update(buffer_path=str(path), split_dir=str(workdir / "splits"),
                  checkpoint_dir=str(workdir / "run"))
    dataset = ReplayBufferDataset(path)
    train, val, info = split_dataset(dataset, str(path), 0, 0.2, config["split_dir"])
    return {"config": config, "dataset": dataset, "train": train, "val": val, "info": info}
