#!/usr/bin/env python3
"""Time one stage: how long is an epoch, and how much of it is the data?

    python scripts/benchmark.py configs/world_model.yaml
    python scripts/benchmark.py configs/world_model.yaml --set batch_size=96

It runs a few dozen real training steps on the real buffer and scales up, which
is accurate enough to choose a batch size and far quicker than timing an epoch.

Read the result on a quiet machine. These models are big enough that a batch
too large for memory does not fail, it swaps -- and one swapping run leaves the
next few measurements wrong too. If a number looks implausible, check
`sysctl vm.swapusage` before believing it.
"""
import io
import contextlib
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.dreamer.config import apply_overrides, load_config, parse_args, validate  # noqa: E402
from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402
from src.dreamer.stages import STAGES  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402

ROWS_TIMED = 3000  # enough steps to average over, at any batch size


def main():
    args = parse_args()
    config = validate(apply_overrides(load_config(args.config), args.set))
    seed_everything(config["seed"])
    dataset = ReplayBufferDataset(config["buffer_path"])
    train_subset, _, split_info = split_dataset(
        dataset, config["buffer_path"], config["seed"], config["val_fraction"],
        config["split_dir"])

    device = get_device()
    batch_size, workers = config["batch_size"], config["num_workers"]
    steps_per_epoch = len(train_subset) // batch_size
    batches = max(8, ROWS_TIMED // batch_size)

    def sync():
        if device.type == "mps":
            torch.mps.synchronize()

    def report(label, seconds, count):
        per_batch = seconds / count
        print(f"  {label:26s} {per_batch * 1000:8.1f} ms/batch"
              f"  ->{per_batch * steps_per_epoch:7.1f}s per epoch")

    loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                        num_workers=workers, persistent_workers=workers > 0)
    print(f"{config['stage']} on {device}: batch {batch_size}, {workers} workers, "
          f"{len(train_subset)} rows, {steps_per_epoch} steps per epoch")

    iterator = iter(loader)
    next(iterator)
    start = time.perf_counter()
    for _ in range(batches):
        next(iterator)
    report("loading only", time.perf_counter() - start, batches)

    with contextlib.redirect_stdout(io.StringIO()):
        stage = STAGES[config["stage"]](config, device, train_subset, split_info)
    for module_name, module in stage.modules.items():
        module.train(module_name in stage.trainable)
    stage.training = True
    parameters = [p for module in stage.trainable.values() for p in module.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=config["optimizer"]["lr"])
    print(f"  {sum(p.numel() for p in parameters) / 1e6:.2f}M trainable parameters")

    def train_steps(count):
        for _ in range(count):
            output = stage.forward(next(iterator))
            optimizer.zero_grad()
            output.loss.backward()
            if config.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(parameters, config["grad_clip"])
            optimizer.step()

    train_steps(3)
    sync()
    start = time.perf_counter()
    train_steps(batches)
    sync()
    report("forward+backward+step", time.perf_counter() - start, batches)


if __name__ == "__main__":
    main()
