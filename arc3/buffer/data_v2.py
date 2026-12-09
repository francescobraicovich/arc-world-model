"""
Data v2: transitions for the world model, the reward head and the search study (docs/PLAN.md, 7.1).

Each *group* is a start grid, a target and 3 or 4 trajectories towards it (one successful program, two or three that fail,
some branching from intermediate states of the successful one; see buffer/trajectories.py). Start grids come from

* `random`     independent random cells, as before;
* `rearc`      re-ARC generators (rearc/), both grids of a generated pair; the train/val/test split is by task id;
* `arc_train`  real ARC-1 training grids of the held-out (val and test) tasks   -- evaluation only;
* `arc_eval`   real ARC-1 evaluation-set grids that fit the canvas              -- evaluation only.

Only raw facts are stored: grids, the action triple, the colour and selection mask the DSL computed, and the ids and depth
fields below. No reward and no `done`: `buffer/rewards.py` computes both from the stored grids when the data is loaded.

    python -m buffer.data_v2 generate  --out buffer/data/v2/slice            # every shard locally, then merge
    python -m buffer.data_v2 generate  --out buffer/data/v2/full --shard-index 3 --num-shards 200 --rows 5000000
    python -m buffer.data_v2 merge     --out buffer/data/v2/full             # after all shards wrote <out>.part*.pt
    python -m buffer.data_v2 eval-sets --out buffer/data/v2/eval --arc-dir <folder with the official ARC-1 json files>

Writes <out>.pt (a dict of equal-length tensors, one row per transition) and <out>.manifest.json (everything else).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from buffer.generation_core import load_yaml_config, sample_random_grid          # noqa: E402
from buffer.interpreter import Interpreter, grid_hash, is_one_colour             # noqa: E402
from buffer.trajectories import Group, make_group, shortest_within_two           # noqa: E402
from dsl.utils.padding import pad_grid                                           # noqa: E402
from reward import REWARD_VERSION, RewardConfig                                  # noqa: E402

FORMAT = "arc3-data-v2"
CATEGORIES = ("random", "rearc", "arc_train", "arc_eval")
KINDS = ("success", "branch", "walk")
SPLITS = ("train", "val", "test")
DEFAULT_CONFIG = PROJECT_ROOT / "buffer" / "data_v2_config.yaml"

GRID_COLUMNS = ("state", "next_state", "target_state", "selection_mask")
COLUMN_DTYPES = {
    **{name: torch.int8 for name in GRID_COLUMNS},
    "action_colour": torch.int16, "action_selection": torch.int16, "action_transform": torch.int16, "colour": torch.int16,
    "group_id": torch.int64, "trajectory_id": torch.int64, "pair_hash": torch.int64,
    "category": torch.int8, "kind": torch.int8, "split": torch.int8, "task_id": torch.int16,
    "step_index": torch.int16, "branch_step": torch.int16, "step_distance_to_target": torch.int16,
    "depth": torch.int16, "changing_depth": torch.int16, "pruned_depth": torch.int16, "within_two": torch.int8,
}


# ───────────────────────────────────────────────────────────────────── #
# Configuration and the task vocabulary
# ───────────────────────────────────────────────────────────────────── #
def load_config(path: Optional[str] = None) -> dict:
    return load_yaml_config(str(path or DEFAULT_CONFIG))


def load_rearc_tasks(cfg: dict) -> dict:
    return json.loads((PROJECT_ROOT / cfg["rearc"]["tasks_file"]).read_text())


def task_vocabulary(cfg: dict, extra: Tuple[str, ...] = ()) -> List[str]:
    """Task ids, re-ARC tasks first (sorted), then `extra` (sorted). `task_id` in the data indexes this list."""
    rearc = sorted({t for ids in load_rearc_tasks(cfg)["tasks"].values() for t in ids})
    return rearc + sorted(set(extra) - set(rearc))


# ───────────────────────────────────────────────────────────────────── #
# Where start grids come from
# ───────────────────────────────────────────────────────────────────── #
def random_starts(cfg: dict, rng: np.random.Generator) -> Iterator[Tuple[np.ndarray, Optional[str], str]]:
    spec = cfg["random_grids"]
    while True:
        start = sample_random_grid(rng, spec["h_lambda"], spec["w_lambda"], spec["max_colours"], max_size=cfg["canvas_size"])
        if not is_one_colour(start):
            yield start, None, ""                       # the split is decided from the (start, target) hash


def rearc_starts(cfg: dict, rng: np.random.Generator, shard: int, counters: Counter) -> Iterator[Tuple[np.ndarray, Optional[str], str]]:
    from rearc.sample import DrawFailed, call_ceiling, draw_pair
    spec = cfg["rearc"]
    tasks = load_rearc_tasks(cfg)["tasks"]
    names = list(spec["split_mass"])
    mass = np.asarray([spec["split_mass"][n] for n in names], dtype=float)
    mass /= mass.sum()
    low, high = spec["ceiling_range"]
    canvas, counter = cfg["canvas_size"], 0
    while True:
        split = names[int(rng.choice(len(names), p=mass))]
        task = tasks[split][int(rng.integers(len(tasks[split])))]
        key = f"{cfg['seed']}:{shard}:{counter}"
        counter += 1
        try:
            pair = draw_pair(task, key, 0.0, call_ceiling(key, low, high), spec.get("timeout", 5.0))
        except DrawFailed as failure:
            counters["rearc_draw_failed:" + failure.reason] += 1
            continue
        for grid in pair:
            if max(grid.shape) > canvas:
                counters["rearc_grid_too_large"] += 1
            elif is_one_colour(grid):
                counters["rearc_one_colour_start"] += 1
            else:
                yield grid, split, task


def load_real_grids(arc_dir: Path, which: str, canvas: int, only_tasks=None) -> Dict[str, List[np.ndarray]]:
    """Task id -> distinct grids (inputs and outputs, train and test) of an official ARC-1 file that fit the canvas and have two colours or more."""
    challenges = json.loads((arc_dir / f"arc-agi_{which}_challenges.json").read_text())
    solutions = json.loads((arc_dir / f"arc-agi_{which}_solutions.json").read_text())
    out: Dict[str, List[np.ndarray]] = {}
    for task_id in sorted(challenges):
        if only_tasks is not None and task_id not in only_tasks:
            continue
        task, seen, grids = challenges[task_id], set(), []
        raw = [g for pair in task["train"] for g in (pair["input"], pair["output"])]
        raw += [t["input"] for t in task["test"]] + list(solutions[task_id])
        for g in raw:
            grid = np.asarray(g, dtype=np.int8)
            if max(grid.shape) <= canvas and not is_one_colour(grid) and grid_hash(grid) not in seen:
                seen.add(grid_hash(grid))
                grids.append(grid)
        if grids:
            out[task_id] = grids
    return out


def eval_plan(cfg: dict, arc_dir: Path) -> List[Tuple[np.ndarray, str, str, str]]:
    """The finite list of (start, category, split, task) for the evaluation sets, each grid repeated `starts_per_grid` times."""
    canvas, repeat = cfg["canvas_size"], cfg["eval_sets"]["starts_per_grid"]
    held_out = load_rearc_tasks(cfg)["tasks"]
    plan = []
    for split in ("val", "test"):
        for task, grids in sorted(load_real_grids(arc_dir, "training", canvas, set(held_out[split])).items()):
            plan += [(g, "arc_train", split, task) for g in grids for _ in range(repeat)]
    for task, grids in sorted(load_real_grids(arc_dir, "evaluation", canvas).items()):
        plan += [(g, "arc_eval", "test", task) for g in grids for _ in range(repeat)]
    return plan


# ───────────────────────────────────────────────────────────────────── #
# Rows
# ───────────────────────────────────────────────────────────────────── #
class Rows:
    def __init__(self):
        self.columns: Dict[str, list] = {name: [] for name in COLUMN_DTYPES}
        self.count = 0

    def add_group(self, group: Group, *, canvas: int, group_id: int, pair_hash: int, category: int, split: int, task: int):
        shape = (canvas, canvas)
        target = pad_grid(group.target, shape)
        depth = group.depth
        trajectories = [group.success] + group.negatives
        for index, trajectory in enumerate(trajectories):
            first = max(trajectory.branch_step, 0)
            for position, step in enumerate(trajectory.steps):
                c = self.columns
                c["state"].append(pad_grid(step.state, shape))
                c["next_state"].append(pad_grid(step.next_state, shape))
                c["target_state"].append(target)
                c["selection_mask"].append(pad_grid(step.mask.astype(np.int8), shape))
                c["action_colour"].append(step.action[0])
                c["action_selection"].append(step.action[1])
                c["action_transform"].append(step.action[2])
                c["colour"].append(step.colour)
                c["group_id"].append(group_id)
                c["trajectory_id"].append(group_id * 4 + index)
                c["pair_hash"].append(pair_hash)
                c["category"].append(category)
                c["kind"].append(KINDS.index(trajectory.kind))
                c["split"].append(split)
                c["task_id"].append(task)
                c["step_index"].append(first + position)
                c["branch_step"].append(trajectory.branch_step)
                c["step_distance_to_target"].append(depth - position if trajectory.kind == "success" else -1)
                c["depth"].append(depth)
                c["changing_depth"].append(depth)       # every action of a success program changes the grid
                c["pruned_depth"].append(group.pruned_depth)
                c["within_two"].append(group.within_two)
                self.count += 1

    def tensors(self) -> Dict[str, torch.Tensor]:
        out = {}
        for name, dtype in COLUMN_DTYPES.items():
            values = self.columns[name]
            array = np.stack(values) if name in GRID_COLUMNS else np.asarray(values)
            out[name] = torch.from_numpy(array).to(dtype)
        return out


def split_from_hash(pair_hash: int, fractions: dict) -> str:
    """Random grids: the split follows from the (start, target) pair alone, so a pair can never sit in two splits."""
    u = (pair_hash & 0xFFFFFFFF) / 2 ** 32
    if u < fractions["test"]:
        return "test"
    if u < fractions["test"] + fractions["val"]:
        return "val"
    return "train"


# ───────────────────────────────────────────────────────────────────── #
# One shard
# ───────────────────────────────────────────────────────────────────── #
def run_shard(job: dict) -> dict:
    """Generate one shard and write <out>.part<shard>.pt and .json. Everything is a function of (config, shard)."""
    cfg, shard, out = job["cfg"], job["shard"], Path(job["out"])
    mode, quota = job["mode"], job.get("rows")
    began = time.perf_counter()
    interp = Interpreter(cfg["action_preset"])
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], shard]))
    counters: Counter = Counter()
    vocabulary = job["vocabulary"]
    task_index = {name: i for i, name in enumerate(vocabulary)}
    rows, seen_pairs, local = Rows(), set(), 0
    canvas = cfg["canvas_size"]
    two_fraction = cfg["within_two_fraction"]

    if mode == "train":
        weights = np.asarray([cfg["categories"].get(name, 0.0) for name in CATEGORIES[:2]], dtype=float)
        weights /= weights.sum()
        sources = [random_starts(cfg, rng), rearc_starts(cfg, rng, shard, counters)]
        feed = None
    else:
        plan = job["plan"][shard::job["num_shards"]]
        feed = iter(plan)

    while quota is None or rows.count < quota:
        if mode == "train":
            category = int(rng.choice(len(weights), p=weights))
            start, split_name, task_name = next(sources[category])
            category_name = CATEGORIES[category]
        else:
            item = next(feed, None)
            if item is None:
                break
            start, category_name, split_name, task_name = item
            category = CATEGORIES.index(category_name)
        group = make_group(interp, start, rng, counters, depth_spec=cfg["depth"], negatives=tuple(cfg["negatives"]),
                           walk_probability=cfg["walk_probability"])
        if group is None:
            counters["group_failed"] += 1
            continue
        pair_hash = grid_hash(start, group.target)
        if pair_hash in seen_pairs:
            counters["duplicate_pair_in_shard"] += 1
            continue
        seen_pairs.add(pair_hash)
        if split_name is None:
            split_name = split_from_hash(pair_hash, cfg["random_split"])
        if group.within_two == -1 and rng.random() < two_fraction.get(split_name, 0.0):
            group.within_two = 1 if shortest_within_two(interp, start, group.target) else 0
            counters["within_two_computed"] += 1
        rows.add_group(group, canvas=canvas, group_id=(shard << 32) | local, pair_hash=pair_hash, category=category,
                       split=SPLITS.index(split_name), task=task_index.get(task_name, -1))
        counters["groups"] += 1
        local += 1

    tensors = rows.tensors() if rows.count else {}
    torch.save(tensors, _path(out, f".part{shard:03d}.pt"))
    stats = {"shard": shard, "rows": rows.count, "groups": local, "seconds": time.perf_counter() - began,
             "counters": dict(counters)}
    _path(out, f".part{shard:03d}.json").write_text(json.dumps(stats))
    return stats


# ───────────────────────────────────────────────────────────────────── #
# Merge
# ───────────────────────────────────────────────────────────────────── #
def _path(out: Path, extension: str) -> Path:
    """`out` plus an extension, whatever dots `out` already has."""
    return out.parent / (out.name + extension)


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def resolve_pair_clashes(data: dict):
    """Remove the copies of a (start, target) pair that sit in more than one split: a pair in training and in an
    evaluation split would let the reward head see in training what it is tested on, so the evaluation copy stays and
    the training groups go. A pair in both evaluation splits (two tiny grids that different re-ARC tasks draw alike)
    keeps its validation copy, since every choice is made on validation, and loses the test one.
    Returns the data and the numbers of groups dropped from training and from test."""
    counts = {}
    for split in ("train", "test"):
        pairs = torch.unique(torch.stack([data["pair_hash"], data["split"].long()], dim=1), dim=0)
        values, n = torch.unique(pairs[:, 0], return_counts=True)
        drop = torch.isin(data["pair_hash"], values[n > 1]) & (data["split"] == SPLITS.index(split))
        counts[split] = len(set(data["group_id"][drop].tolist()))
        if drop.any():
            data = {name: value[~drop] for name, value in data.items()}
    return data, counts["train"], counts["test"]


def merge(cfg: dict, out: Path, mode: str, vocabulary: List[str]) -> dict:
    """Concatenate the parts in shard order, drop training groups whose (start, target) pair also sits in another split,
    and write <out>.pt and <out>.manifest.json."""
    parts = sorted(out.parent.glob(f"{out.name}.part*.pt"))
    if not parts:
        raise FileNotFoundError(f"no parts named {out.name}.part*.pt in {out.parent}")
    loaded = [torch.load(p, weights_only=True) for p in parts]
    stats = [json.loads(p.with_suffix(".json").read_text()) for p in parts]
    loaded = [t for t in loaded if t]
    data = {name: torch.cat([t[name] for t in loaded]) for name in COLUMN_DTYPES}

    data, dropped_groups, dropped_test_groups = resolve_pair_clashes(data)
    rows = len(data["state"])
    groups = len(set(data["group_id"].tolist()))

    torch.save(data, _path(out, ".pt"))
    counters: Counter = Counter()
    for s in stats:
        counters.update(s["counters"])

    def table(column_a, names_a, column_b, names_b):
        grid = {}
        for a, name_a in enumerate(names_a):
            for b, name_b in enumerate(names_b):
                mask = (data[column_a] == a) & (data[column_b] == b)
                if mask.any():
                    grid[f"{name_a}/{name_b}"] = {"rows": int(mask.sum()), "groups": len(set(data["group_id"][mask].tolist()))}
        return grid

    first_row = (data["kind"] == 0) & (data["step_index"] == 0)          # one row per group
    tasks_file = PROJECT_ROOT / cfg["rearc"]["tasks_file"]
    interp = Interpreter(cfg["action_preset"])
    manifest = {
        "format": FORMAT, "mode": mode, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arc3_commit": _git("rev-parse", "HEAD"), "arc3_dirty": bool(_git("status", "--porcelain")),
        "seed": cfg["seed"], "shards": len(parts), "config": cfg,
        "reward": {"stored": False, "version": REWARD_VERSION, "config": RewardConfig().manifest(),
                   "note": "compute rewards and done from the stored grids with buffer/rewards.py"},
        "action_space": interp.manifest(),
        "canvas_size": cfg["canvas_size"], "pad_value": -1,
        "codes": {"category": list(CATEGORIES), "kind": list(KINDS), "split": list(SPLITS)},
        "tasks": vocabulary,
        "columns": {name: {"dtype": str(dtype).replace("torch.", ""), "per_row_shape": list(data[name].shape[1:])}
                    for name, dtype in COLUMN_DTYPES.items()},
        "rearc": {"tasks_file": cfg["rearc"]["tasks_file"], "tasks_file_sha256": hashlib.sha256(tasks_file.read_bytes()).hexdigest(),
                  "split_sizes": {k: len(v) for k, v in load_rearc_tasks(cfg)["tasks"].items()}},
        "counts": {"rows": rows, "groups": groups,
                   "by_category_split": table("category", CATEGORIES, "split", SPLITS),
                   "by_category_kind": table("category", CATEGORIES, "kind", KINDS),
                   "rows_by_kind": {k: int((data["kind"] == i).sum()) for i, k in enumerate(KINDS)},
                   "groups_by_depth": {int(d): int(((data["depth"] == d) & first_row).sum()) for d in data["depth"].unique().tolist()},
                   "groups_by_pruned_depth": {int(d): int(((data["pruned_depth"] == d) & first_row).sum())
                                              for d in data["pruned_depth"].unique().tolist()},
                   "groups_by_within_two": {str(v): int(((data["within_two"] == v) & first_row).sum()) for v in (-1, 0, 1)}},
        "counters": dict(counters), "pair_clash_groups_dropped_from_train": dropped_groups,
        "pair_clash_groups_dropped_from_test": dropped_test_groups,
        "seconds_per_shard": [round(s["seconds"], 1) for s in stats],
    }
    _path(out, ".manifest.json").write_text(json.dumps(manifest, indent=1))
    for p in parts:
        p.unlink()
        p.with_suffix(".json").unlink()
    return manifest


# ───────────────────────────────────────────────────────────────────── #
# Command line
# ───────────────────────────────────────────────────────────────────── #
def _run(jobs: List[dict], workers: int) -> None:
    if workers <= 1 or len(jobs) == 1:
        for job in jobs:
            print(run_shard(job), flush=True)
        return
    with Pool(workers) as pool:
        for stats in pool.imap(run_shard, jobs):
            print({k: v for k, v in stats.items() if k != "counters"}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "merge", "eval-sets"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=None)
        p.add_argument("--out", required=True, help="path without extension")
        if name != "merge":
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--num-shards", type=int, default=None)
            p.add_argument("--shard-index", type=int, default=None, help="generate only this shard (no merge)")
            p.add_argument("--seed", type=int, default=None)
        if name == "generate":
            p.add_argument("--rows", type=int, default=None, help="total rows across all shards")
        if name == "eval-sets":
            p.add_argument("--arc-dir", required=True)
        if name == "merge":
            p.add_argument("--mode", default="train", choices=["train", "eval"])
            p.add_argument("--arc-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if getattr(args, "seed", None) is not None:
        cfg["seed"] = args.seed
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.command == "merge":
        extra = tuple(load_real_grids(Path(args.arc_dir), "evaluation", cfg["canvas_size"])) if args.mode == "eval" else ()
        manifest = merge(cfg, out, args.mode, task_vocabulary(cfg, extra))
        print(json.dumps(manifest["counts"]["by_category_split"], indent=1))
        return

    shards = args.num_shards or cfg["shards"]
    if args.command == "generate":
        total = args.rows or cfg["rows"]
        per_shard = -(-total // shards)
        vocabulary, mode, plan = task_vocabulary(cfg), "train", None
    else:
        arc_dir = Path(args.arc_dir)
        plan = eval_plan(cfg, arc_dir)
        vocabulary = task_vocabulary(cfg, tuple(load_real_grids(arc_dir, "evaluation", cfg["canvas_size"])))
        mode, per_shard = "eval", None
        print(f"{len(plan)} evaluation starts")
    indices = range(shards) if args.shard_index is None else [args.shard_index]
    jobs = [{"cfg": cfg, "shard": i, "out": str(out), "mode": mode, "rows": per_shard, "vocabulary": vocabulary,
             "plan": plan, "num_shards": shards} for i in indices]
    _run(jobs, args.workers)
    if args.shard_index is None:
        manifest = merge(cfg, out, mode, vocabulary)
        print(json.dumps(manifest["counts"]["by_category_split"], indent=1))


if __name__ == "__main__":
    main()
