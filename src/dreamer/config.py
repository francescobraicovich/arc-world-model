"""Loading configs: one base plus a small file per network.

A stage config names the file it extends and overrides only what differs, so
the things every stage must agree on -- the buffer, the seed, the split, the
encoder -- are written once. `split_dir`, `seed` and `val_fraction` in
particular decide which cached split file is used, so a stage that quietly
changed one of them would train against a different validation set.

The merged result is a plain dict, and it is what gets written next to a run's
outputs and stored in its checkpoint.
"""
import argparse
import copy
from pathlib import Path

import yaml

REQUIRED = ("stage", "buffer_path", "seed", "val_fraction", "split_dir", "checkpoint_dir",
            "batch_size", "num_epochs", "optimizer", "monitor", "patience")

# Keys that older config.yaml files spell differently: old dotted key -> current dotted key.
LEGACY_KEY_ALIASES = {
    "optimizer.lr": "optimizer.learning_rate",
    "amp": "automatic_mixed_precision",
    "device_data": "data_on_device",
}


def merge(base, override):
    """`override` wins, except that nested dicts are merged rather than replaced."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path, _seen=None):
    """Load a YAML config, merged onto the chain of configs it extends."""
    path = Path(path).resolve()
    _seen = _seen or []
    if path in _seen:
        raise ValueError(f"config extends itself: {' -> '.join(str(p) for p in _seen + [path])}")
    config = yaml.safe_load(path.read_text())
    parent = config.pop("extends", None)
    if parent is not None:
        config = merge(load_config(path.parent / parent, _seen + [path]), config)
    return config


def _parent_and_leaf(config, dotted_key, create=False):
    """The dict that holds `dotted_key` (None if a parent is missing) and the key's last part."""
    *parents, leaf = dotted_key.split(".")
    node = config
    for part in parents:
        if not isinstance(node.get(part), dict):
            if not create:
                return None, leaf
            node[part] = {}
        node = node[part]
    return node, leaf


def rename_legacy_keys(config):
    """Rewrite, in place, keys that older configs spell differently to their current spelling."""
    for old, new in LEGACY_KEY_ALIASES.items():
        node, leaf = _parent_and_leaf(config, old)
        if node is None or leaf not in node:
            continue
        target, target_leaf = _parent_and_leaf(config, new, create=True)
        if target_leaf in target:
            raise ValueError(f"config sets both '{old}' (old spelling) and '{new}'")
        target[target_leaf] = node.pop(leaf)
    return config


def validate(config):
    missing = [key for key in REQUIRED if key not in config]
    if missing:
        raise ValueError(f"config is missing required key(s): {', '.join(missing)}")
    monitor = config["monitor"]
    if monitor.get("mode") not in ("min", "max"):
        raise ValueError(f"monitor.mode must be 'min' or 'max', got {monitor.get('mode')!r}")
    return config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train one stage of the world model.")
    parser.add_argument("config", help="stage config, e.g. configs/world_model.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value; KEY may be dotted, e.g. --set optimizer.lr=1e-4")
    return parser.parse_args(argv)


def apply_overrides(config, assignments):
    """Apply `--set a.b=value` assignments, refusing keys the config does not already have."""
    for assignment in assignments:
        key, _, raw = assignment.partition("=")
        if not _:
            raise ValueError(f"--set expects KEY=VALUE, got {assignment!r}")
        if key in LEGACY_KEY_ALIASES:
            node, leaf = _parent_and_leaf(config, key)
            if node is None or leaf not in node:
                key = LEGACY_KEY_ALIASES[key]
        target, *rest = key.split(".")
        node, path = config, [target]
        while rest:
            if target not in node:
                raise KeyError(f"--set {key}: the config has no '{'.'.join(path)}'")
            node, target = node[target], rest.pop(0)
            path.append(target)
        if target not in node:
            raise KeyError(f"--set {key}: the config has no '{'.'.join(path)}'")
        node[target] = yaml.safe_load(raw)
    return config

