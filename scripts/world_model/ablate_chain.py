#!/usr/bin/env python3
"""Is the colour -> mask -> next-state chain load-bearing?

    python scripts/world_model/ablate_chain.py runs/small/chain_seed0 [--rows 6000]

Loads a trained hierarchical network and scores the same validation subset three times: intact,
with the colour distribution handed to the mask head replaced by a uniform one, and with the
predicted mask handed to the next-state head zeroed. If the metrics barely move, the links are
decorative.
"""
import argparse
import os
import pathlib
import sys

os.environ["DREAMER_DEVICE"] = "cpu"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402
from src.dreamer.inference import TrainedModel  # noqa: E402
from src.dreamer.trainer import run_epoch  # noqa: E402
from src.dreamer.utils import seed_everything  # noqa: E402

METRICS = ("color_accuracy", "mask_f1", "cell_accuracy", "changed_accuracy")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", help="run directory of a hierarchical (colour, mask, next grid) network")
    parser.add_argument("--rows", type=int, default=6000, help="validation rows to score")
    args = parser.parse_args()

    model = TrainedModel(args.run, torch.device("cpu"))
    config = model.config
    seed_everything(config["seed"])
    dataset = ReplayBufferDataset(config["buffer_path"])
    train_subset, val_subset, split_info = split_dataset(
        dataset, config["buffer_path"], config["seed"], config["val_fraction"], config["split_dir"])
    # A fixed slice of validation: the question is how the numbers move, not their exact value.
    small = Subset(val_subset.dataset, val_subset.indices[:args.rows])
    model.build(train_subset, split_info)
    stage = model.stage
    if "mask_head" not in stage.modules or "color_head" not in stage.modules:
        raise SystemExit(f"{args.run} is not a hierarchical network (stage {stage.name!r})")

    loader = DataLoader(small, batch_size=192, shuffle=False)
    mask_head, next_state_head = stage.modules["mask_head"], stage.modules["next_state_head"]
    real_mask_forward, real_next_forward = mask_head.forward, next_state_head.forward

    def report(label):
        metrics, _, _ = run_epoch(stage, loader)
        print(f"{label:<28s} " + "  ".join(
            f"{k.replace('_accuracy', '_acc')} {metrics[k]:.4f}" for k in METRICS))
        return metrics

    base = report("intact")

    mask_head.forward = lambda tokens, pad, colour, *rest: real_mask_forward(
        tokens, pad, torch.full_like(colour, 1 / colour.shape[-1]), *rest)
    uniform = report("mask head: colour uniform")
    mask_head.forward = real_mask_forward

    next_state_head.forward = lambda tokens, pad, colour, mask, *rest: real_next_forward(
        tokens, pad, colour, torch.zeros_like(mask), *rest)
    zeroed = report("next-state head: mask 0")
    next_state_head.forward = real_next_forward

    print("\ndelta from intact")
    for label, other in (("colour uniform", uniform), ("mask zeroed", zeroed)):
        print(f"  {label:<16s} " + "  ".join(
            f"{k.replace('_accuracy', '_acc')} {other[k] - base[k]:+.4f}" for k in METRICS[1:]))


if __name__ == "__main__":
    main()
