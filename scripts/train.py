#!/usr/bin/env python3
"""Train one world model (hierarchical, flat or convolutional) from a config.

    python scripts/train.py configs/laptop_scale/chain.yaml
    python scripts/train.py configs/laptop_scale/flat.yaml --set num_epochs=5 --set optimizer.lr=1e-4

Which stage runs, and everything about it, comes from the config: this script
only resolves it, sets up logging, and hands over to the shared trainer.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.dreamer.config import apply_overrides, load_config, parse_args, validate  # noqa: E402
from src.dreamer.stages import STAGES  # noqa: E402
from src.dreamer.trainer import train  # noqa: E402


def wandb_logger(config):
    """A `logger(metrics, step)` backed by wandb, or None if it is unavailable."""
    try:
        import wandb
    except ImportError:
        print("wandb is not installed; continuing without logging.")
        return None
    try:
        wandb.init(project=config.get("wandb_project", config["stage"]), config=config,
                   settings=wandb.Settings(init_timeout=180))
    except Exception as error:  # an unreachable or unconfigured wandb must not stop training
        print(f"wandb init failed ({error}); continuing without logging.")
        return None
    return lambda metrics, step: wandb.log(metrics, step=step)


def main(argv=None):
    args = parse_args(argv)
    config = validate(apply_overrides(load_config(args.config), args.set))
    if config["stage"] not in STAGES:
        raise SystemExit(f"unknown stage {config['stage']!r}; expected one of {', '.join(STAGES)}")
    logger = wandb_logger(config)
    try:
        train(config, STAGES[config["stage"]], logger=logger)
    finally:
        if logger is not None:
            import wandb
            wandb.finish()


if __name__ == "__main__":
    main()
