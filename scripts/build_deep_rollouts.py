#!/usr/bin/env python3
"""Build the 50-step programs that every run is scored on (src/dreamer/deep_rollout.py), once, on a CPU.

    python scripts/build_deep_rollouts.py --out data/v2_rollout50.pt

Start grids: the validation split's groups of random and re-ARC grids (training file) and of real ARC grids of
held-out tasks (evaluation file). Actions: drawn uniformly from the triples that are not held out (`seen`, which every
run trained on, since the held-out triples are one file for all seeds) and from all 2,070 (`any`). Both families use
the same starts. The true grids come from arc3's DSL (`buffer/interpreter.py`), which needs `--arc3`.

Before building, the interpreter is checked against the stored rows: it has to reproduce their next grids exactly.
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dreamer.actions import NUM_S, NUM_T  # noqa: E402
from src.dreamer.deep_rollout import DEPTH, build_programs, replay_agreement  # noqa: E402
from src.dreamer.evaluation import select  # noqa: E402


def starts_of(data, category, split, count, rng):
    """Padded start grids of `count` distinct groups: the first row of each group's success program."""
    indices = np.asarray(select(data, category, split), dtype=np.int64)
    first = indices[(data["kind"][indices].numpy() == 0) & (data["step_index"][indices].numpy() == 0)]
    first = first[np.unique(data["group_id"][first].numpy(), return_index=True)[1]]
    chosen = np.sort(rng.choice(first, size=min(count, len(first)), replace=False))
    return data["state"][chosen].numpy().astype(np.int8), data["group_id"][chosen].numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/v2_full.pt")
    parser.add_argument("--eval-data", default="data/v2_eval.pt")
    parser.add_argument("--holdout", default="splits/v2_full_holdout0.1_seed0.json")
    parser.add_argument("--arc3", default="arc3")
    parser.add_argument("--programs", type=int, default=2000, help="programs per set and family")
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/v2_rollout50.pt")
    args = parser.parse_args()

    sys.path.insert(0, str(pathlib.Path(args.arc3).resolve()))
    from buffer.interpreter import Interpreter  # noqa: E402
    interpreter = Interpreter()
    if interpreter.sizes != (23, 5, 18):
        raise SystemExit(f"arc3's action space is {interpreter.sizes}, not (23, 5, 18)")

    files = {pathlib.Path(args.data).stem: torch.load(args.data, weights_only=False),
             pathlib.Path(args.eval_data).stem: torch.load(args.eval_data, weights_only=False)}
    held = set(json.loads(pathlib.Path(args.holdout).read_text())["heldout_triples"])
    everything = np.arange(interpreter.num_actions)
    seen = np.array([n for n in everything if n not in held])
    print(f"{len(seen)} seen triples, {len(held)} held out")

    plan = [(pathlib.Path(args.data).stem, "random"), (pathlib.Path(args.data).stem, "rearc"),
            (pathlib.Path(args.eval_data).stem, "arc_train")]
    result, meta = {}, {"depth": args.depth, "seed": args.seed, "heldout_file": args.holdout, "sets": {}}
    started = time.time()
    for label, category in plan:
        data = files[label]
        name = f"{label}/{category}/val"
        agreement = replay_agreement(interpreter, data, np.random.default_rng(0).choice(
            select(data, category, "val"), size=300, replace=False).tolist())
        print(f"{name}: the interpreter reproduces {agreement:.4f} of 300 stored rows")
        if agreement < 0.999:
            raise SystemExit(f"the interpreter does not reproduce the stored rows of {name}")
        rng = np.random.default_rng([args.seed, len(result)])
        starts, groups = starts_of(data, category, "val", args.programs, rng)
        result[name] = {"group_id": torch.as_tensor(groups)}
        for family, pool in (("seen", seen), ("any", everything)):
            programs = build_programs(interpreter, starts, pool, args.depth, np.random.default_rng([args.seed, len(result), len(family)]))
            result[name][family] = programs
            lengths = programs["length"].numpy()
            meta["sets"].setdefault(name, {})[family] = {
                "programs": len(lengths), "reach_depth": int((lengths == args.depth).sum()),
                "mean_length": float(lengths.mean()), "programs_longer_than": {str(h): int((lengths > h).sum()) for h in (1, 5, 10, 20, 30, 40, 49)}}
            print(f"  {family}: {len(lengths)} programs, {int((lengths == args.depth).sum())} reach {args.depth} steps, "
                  f"mean length {lengths.mean():.1f}  ({time.time() - started:.0f}s)")
    torch.save({"programs": result, "meta": meta}, args.out)
    pathlib.Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
