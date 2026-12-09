"""The training loop, shared by every network.

A stage supplies modules and a `forward` that turns one batch into a loss and
some metrics. Everything around that -- the split, the loaders, the optimizer,
clipping, early stopping, checkpointing, logging -- lives here and is driven by
the config, so the networks cannot drift apart in the parts that should be
identical.

Training and validation call the same `Stage.forward`. That is deliberate: the
two used to be separate code paths per script, which is how a validation metric
can end up measuring something training never optimised.
"""
import json
import os
import time
from dataclasses import dataclass, field

import torch
import yaml
from torch.utils.data import DataLoader

from src.dreamer.checkpoint import save_checkpoint
from src.dreamer.config import rename_legacy_keys
from src.dreamer.data import ReplayBufferDataset, split_dataset
from src.dreamer.data.device_loader import DeviceLoader
from src.dreamer.data.holdout import apply_holdout
from src.dreamer.utils import get_device, seed_everything

OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}


@dataclass
class StepOutput:
    """What a stage returns for one batch."""

    loss: torch.Tensor
    # Scalars averaged over samples. Weighting each batch by its size makes the
    # average exact for ratios like accuracy, not just for equal-sized batches.
    metrics: dict = field(default_factory=dict)
    # Tensors concatenated over the epoch, for metrics that cannot be averaged
    # batchwise (R^2 needs the variance of the whole split).
    collect: dict = field(default_factory=dict)


class Stage:
    """What each stage must provide. See src/dreamer/stages/ for the three of them."""

    name = None
    checkpoint_name = None
    # Set by `run_epoch` before each pass. A stage whose forward differs between
    # training and validation -- teacher forcing, say -- reads this rather than
    # guessing from a module's mode, which a frozen encoder would get wrong.
    training = False

    def __init__(self, config, device, train_subset):
        raise NotImplementedError

    def forward(self, batch) -> StepOutput:
        raise NotImplementedError

    def after_step(self):
        """Called after every optimizer step (the EMA target encoder uses this)."""

    def epoch_metrics(self, metrics, collected):
        """Add metrics that need the whole split. `metrics` is already averaged."""
        return metrics

    def checkpoint_extras(self):
        """Extra entries to store alongside the weights."""
        return {}

    def on_finish(self, config, metrics, collected):
        """Called once after the last epoch (the reward stage draws its plot here)."""


def column(name):
    """A short heading for a metric. `next_state_loss` -> `next_state`, `cell_accuracy` -> `cell_acc`."""
    return name.replace("_accuracy", "_acc").replace("_loss", "")[:11] or name


def metric_rows(epoch, train_metrics, val_metrics, elapsed, note, with_header):
    """One epoch as two aligned rows, train above val, under a header printed once.

    Every epoch reports the same metrics, so a table beats one long line of
    `key=value` pairs: a column can be read down the run, which is the only way
    to see whether something is still improving.
    """
    names = list(train_metrics) + [n for n in val_metrics if n not in train_metrics]
    lines = []
    if with_header:
        lines.append("  epoch  split " + "".join(f"{column(n):>12s}" for n in names))
    for label, metrics, tail in (("train", train_metrics, f"   {elapsed:.0f}s"),
                                 ("val", val_metrics, note)):
        cells = "".join(f"{metrics[n]:>12.4f}" if n in metrics else " " * 12 for n in names)
        shown = f"{epoch:>7d}" if label == "train" else " " * 7
        lines.append(f"{shown}  {label:<5s}" + cells + tail)
    return "\n".join(lines)


def build_optimizer(spec, parameters):
    spec = dict(spec)
    name = spec.pop("name").lower()
    if "learning_rate" in spec:
        spec["lr"] = spec.pop("learning_rate")
    if name not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {name!r}; choose from {', '.join(OPTIMIZERS)}")
    return OPTIMIZERS[name](parameters, **spec)


def build_scheduler(spec, optimizer, num_epochs, steps_per_epoch=None):
    """Returns (scheduler, per_step). `cosine` steps once an epoch; `warmup_cosine`
    warms up linearly for `warmup_steps` and then anneals to zero over the rest of
    the run, stepping after every batch, which is what a long run needs."""
    if not spec:
        return None, False
    spec = dict(spec)
    name = spec.pop("name").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=spec.pop("t_max", num_epochs)), False
    if name == "warmup_cosine":
        import math
        total = num_epochs * steps_per_epoch
        warmup = spec.pop("warmup_steps", 1000)

        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor), True
    raise ValueError(f"unknown scheduler {name!r}; choose cosine or warmup_cosine")


def run_epoch(stage, loader, optimizer=None, clip=None, logger=None, log_interval=0, step=0,
              amp=False, scheduler=None, after_batch=None, max_rows=None):
    """One pass over `loader`. Training when `optimizer` is given, validation otherwise.

    `amp` runs the forward pass in bfloat16 on CUDA (weights and optimizer stay
    float32). `scheduler`, when given, is stepped after every optimizer step
    rather than every epoch. `after_batch(rows)`, when given, is called after each
    training step with the number of rows in it (the snapshots by rows seen use it).
    `max_rows` ends a training pass after the first batch that brings it to that many rows.
    """
    training = optimizer is not None
    stage.training = training
    # A module that is not being trained stays in eval mode even during training,
    # so a frozen encoder's dropout does not perturb the modules above it.
    for name, module in stage.modules.items():
        module.train(training and name in stage.trainable)

    totals, collected, seen = {}, {}, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                output = stage.forward(batch)
            if training:
                optimizer.zero_grad()
                output.loss.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in optimizer.param_groups for p in group["params"]], max_norm=clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                stage.after_step()
                step += 1
                if after_batch is not None:
                    after_batch(len(batch["state"]))

            size = len(batch["state"])
            metrics = {"loss": output.loss.item(), **output.metrics}
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value * size
            for key, value in output.collect.items():
                collected.setdefault(key, []).append(value.detach())
            seen += size
            if training and max_rows and seen >= max_rows:
                break

            if training and logger and log_interval and step % log_interval == 0:
                logger({f"batch_{key}": value for key, value in metrics.items()}, step)

    averaged = {key: value / seen for key, value in totals.items()}
    collected = {key: torch.cat(values) for key, values in collected.items()}
    return stage.epoch_metrics(averaged, collected), collected, step


def train(config, stage_class, logger=None):
    """Train one stage. Returns the best validation metrics."""
    config = rename_legacy_keys(config)
    shuffle_generator = seed_everything(config["seed"])

    dataset = ReplayBufferDataset(config["buffer_path"], rewards=bool(config.get("load_rewards")),
                                  arc3=config.get("arc3_path", "arc3"), workers=config.get("num_workers") or 1)
    train_subset, val_subset, split_info = split_dataset(
        dataset, config["buffer_path"], config["seed"], config["val_fraction"], config["split_dir"])
    if config.get("holdout"):
        # Held-out triples leave both training and this validation set; they are
        # scored separately, by scripts/evaluate.py, as val_comp.
        train_subset, val_subset, _ = apply_holdout(train_subset, val_subset, config, split_info)
    # Workers only fetch rows the main process has already chosen, so this is a
    # speed setting and nothing else: same batches, same order, same numbers.
    # Keeping them alive between epochs matters on macOS, where processes are
    # spawned rather than forked and would otherwise be rebuilt for every pass.
    workers = config["num_workers"]
    loader_args = dict(batch_size=config["batch_size"], num_workers=workers,
                       persistent_workers=workers > 0)
    device = get_device()
    if config.get("data_on_device") and device.type == "cuda":
        train_loader = DeviceLoader(train_subset, config["batch_size"], device, shuffle=True,
                                    generator=shuffle_generator)
        val_loader = DeviceLoader(val_subset, config["batch_size"], device)
    else:
        train_loader = DataLoader(train_subset, shuffle=True, generator=shuffle_generator, **loader_args)
        val_loader = DataLoader(val_subset, shuffle=False, **loader_args)
    amp = bool(config.get("automatic_mixed_precision")) and device.type == "cuda"
    # Built after the split so the module weights always draw from the same point
    # in the seeded RNG stream, whatever the buffer contains.
    stage = stage_class(config, device, train_subset, split_info)

    save_path = os.path.join(config["checkpoint_dir"], stage.checkpoint_name)
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    # The effective config, after merging and any --set, so the run can be
    # repeated with `python scripts/train.py <run dir>/config.yaml`.
    with open(os.path.join(config["checkpoint_dir"], "config.yaml"), "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    parameters = [p for module in stage.trainable.values() for p in module.parameters()]
    # Config `action_table_lr_multiplier`: the action embedding tables (the one holistic table, or the three small
    # compositional ones) get this multiple of the learning rate. A holistic row is updated only when its action is in
    # the batch, so at the shared rate it learns far more slowly than the 23 + 5 + 18 compositional rows.
    multiplier = config.get("action_table_lr_multiplier", 1.0)
    if multiplier != 1.0:
        tables = ("action_embedder", "colour_embedder", "selection_embedder", "transform_embedder")
        table = [p for name, module in stage.trainable.items() if name in tables for p in module.parameters()]
        rest = [p for name, module in stage.trainable.items() if name not in tables for p in module.parameters()]
        base = config["optimizer"].get("learning_rate", config["optimizer"].get("lr"))
        parameters = [{"params": rest, "lr": base}, {"params": table, "lr": base * multiplier}]
    optimizer = build_optimizer(config["optimizer"], parameters)
    steps = -(-len(train_subset) // config["batch_size"])
    # Config `train_rows`: a run of its own length, for the low-data budgets. It trains on this many rows (whole batches)
    # in one pass, with the learning-rate schedule spread over exactly those steps (use `warmup_cosine`), then
    # validates once. A snapshot of a long run is taken at a high learning rate; this run ends at zero.
    train_rows = config.get("train_rows")
    num_epochs = 1 if train_rows else config["num_epochs"]
    if train_rows:
        steps = min(steps, -(-train_rows // config["batch_size"]))
    scheduler, per_step = build_scheduler(config.get("scheduler"), optimizer, num_epochs, steps)

    # Checkpoints at fixed numbers of training rows seen (config `snapshot_rows`), for the learning curves of the
    # low-data regime: written without optimizer state, named snapshot_rows<N>.pth, plus last.pth at the end.
    pending_snapshots = sorted(config.get("snapshot_rows") or [])
    rows_seen = 0

    def after_batch(rows):
        nonlocal rows_seen
        rows_seen += rows
        while pending_snapshots and rows_seen >= pending_snapshots[0]:
            at = pending_snapshots.pop(0)
            save_checkpoint(os.path.join(config["checkpoint_dir"], f"snapshot_rows{at}.pth"), stage.modules, config,
                            split_info, rows_seen=rows_seen, epoch=epoch)

    monitor, mode = config["monitor"]["key"], config["monitor"]["mode"]
    better = (lambda new, best: new < best) if mode == "min" else (lambda new, best: new > best)
    best_value = float("inf") if mode == "min" else float("-inf")
    best_metrics, epochs_no_improve, step = {}, 0, 0
    epoch, epoch_metrics, val_metrics, val_collected = 0, {}, {}, {}

    print(f"\nTraining {stage.name} on {device}")
    print(f"  data      {len(train_subset):,} train / {len(val_subset):,} val rows "
          f"from {config['buffer_path']}")
    print(f"  schedule  {config['batch_size']} per batch, {steps} steps an epoch, "
          f"up to {num_epochs} epochs" + (f", one pass of {train_rows:,} rows" if train_rows else ""))
    print(f"  stopping  on {monitor} ({mode}) after {config['patience']} epochs without improvement")
    print(f"  writing   {config['checkpoint_dir']}\n")

    for epoch in range(1, num_epochs + 1):
        started = time.time()
        train_metrics, _, step = run_epoch(
            stage, train_loader, optimizer=optimizer, clip=config.get("grad_clip"),
            logger=logger, log_interval=config.get("log_interval", 0), step=step,
            amp=amp, scheduler=scheduler if per_step else None, after_batch=after_batch, max_rows=train_rows)
        val_metrics, val_collected, _ = run_epoch(stage, val_loader, amp=amp)

        epoch_metrics = {**{f"train_{k}": v for k, v in train_metrics.items()},
                         **{f"val_{k}": v for k, v in val_metrics.items()}}
        if monitor not in epoch_metrics:
            raise KeyError(f"monitor.key {monitor!r} is not among this stage's metrics: "
                           f"{', '.join(sorted(epoch_metrics))}")
        if scheduler is not None:
            epoch_metrics["learning_rate"] = optimizer.param_groups[0]["lr"]

        improved = better(epoch_metrics[monitor], best_value)
        if improved:
            best_value = epoch_metrics[monitor]
            best_metrics = epoch_metrics
            epochs_no_improve = 0
            save_checkpoint(save_path, stage.modules, config, split_info,
                            epoch=epoch, metrics=epoch_metrics,
                            optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict() if scheduler else None,
                            **stage.checkpoint_extras())
        else:
            epochs_no_improve += 1

        note = ("   * best, saved" if improved
                else f"   ({epochs_no_improve}/{config['patience']} without improvement)")
        if scheduler is not None and improved:
            note += f"   lr {optimizer.param_groups[0]['lr']:.2e}"
        print(metric_rows(epoch, train_metrics, val_metrics, time.time() - started, note,
                          with_header=epoch == 1))
        if logger:
            logger({"epoch": epoch, **epoch_metrics}, step)
        if scheduler is not None and not per_step:
            scheduler.step()
        if epochs_no_improve >= config["patience"]:
            print(f"Early stopping: no improvement in {monitor} for {config['patience']} epochs.")
            break

    save_checkpoint(os.path.join(config["checkpoint_dir"], "last.pth"), stage.modules, config, split_info,
                    rows_seen=rows_seen, epoch=epoch)
    stage.on_finish(config, val_metrics, val_collected)
    metrics_path = os.path.join(config["checkpoint_dir"], "metrics.json")
    with open(metrics_path, "w") as handle:
        json.dump({"stage": stage.name, "monitor": monitor, "best": best_metrics,
                   "final": epoch_metrics, "epochs": epoch}, handle, indent=2)
    print(f"Best {monitor}: {best_value:.4f}. Checkpoint {save_path}, metrics {metrics_path}")
    return best_metrics
