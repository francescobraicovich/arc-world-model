#!/usr/bin/env python3
"""Why do moves fail when recolourings do not? Score each (selection, transform) pair.

    python scripts/world_model/analyse_geometry.py runs/small/chain_seed0 [--split train]

One-step accuracy splits cleanly by transform: recolourings are near-solved and
the five that move cells (flips, rotations, gravity) are not. Two explanations
predict different things:

* **routing**: the model cannot send a colour from one position to another. Then
  even a whole-grid flip (`all_cells`), a fixed permutation of positions, fails.
* **extent**: it can route, but cannot work out the region to move (the
  selection's bounding box, which rotation and flips are applied within). Then
  `all_cells` flips succeed and object-level ones fail.

It also separates *where* from *what*: for the moving transforms, how well the
set of cells predicted to change matches the set that does change (F1), and how
often a cell that is correctly predicted to change gets the right colour.
`--split train` scores 40,000 training rows instead: if moves fail there too,
the model is underfitting them, not failing to generalise.
Writes <run>/geometry.json (or geometry_train.json).
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from src.dreamer.actions import SELECTION_FNS, TRANSFORM_FNS  # noqa: E402
from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402
from src.dreamer.data.holdout import apply_holdout  # noqa: E402
from src.dreamer.inference import BATCH, TrainedModel, rows  # noqa: E402
from src.dreamer.search.ranking import MOVES  # noqa: E402
from src.dreamer.utils import get_device  # noqa: E402


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    args = parser.parse_args()
    run_dir = args.run_dir
    model = TrainedModel(run_dir, get_device())
    config = model.config
    dataset = ReplayBufferDataset(config["buffer_path"])
    train, val, info = split_dataset(dataset, config["buffer_path"], config["seed"],
                                     config["val_fraction"], config["split_dir"])
    train, val, _ = apply_holdout(train, val, config, info)
    model.build(train, info)
    data = dataset.data
    indices = torch.tensor(val.indices)
    if args.split == "train":
        pick = torch.randperm(len(train.indices), generator=torch.Generator().manual_seed(0))[:40000]
        indices = torch.tensor(train.indices)[pick]

    tallies = {}
    for start in range(0, len(indices), BATCH):
        index = indices[start:start + BATCH]
        batch = rows(data, index)
        n = len(index)
        predicted = model.predict_grid(batch)
        state, truth = batch["state"].view(n, -1), batch["next_state"].view(n, -1)
        cells = state != -1
        changed, predicted_changed = (truth != state) & cells, (predicted != state) & cells
        correct = (predicted == truth) & cells
        for i in range(n):
            key = (SELECTION_FNS[batch["action_selection"][i]], TRANSFORM_FNS[batch["action_transform"][i]])
            t = tallies.setdefault(key, torch.zeros(7, dtype=torch.long))
            t += torch.stack([
                (correct[i] & changed[i]).sum(), changed[i].sum(),
                (predicted_changed[i] & changed[i]).sum(), predicted_changed[i].sum(),
                (correct[i] & changed[i] & predicted_changed[i]).sum(),
                (correct[i] | ~cells[i]).all().long(), torch.tensor(1)])

    def ratio(a, b):
        return a / b if b else None

    report = {}
    for (selection, transform), t in sorted(tallies.items()):
        hit, total, both, said, right_colour, exact, count = t.tolist()
        report.setdefault(transform, {})[selection] = {
            "n": count, "changed_accuracy": ratio(hit, total), "exact_match": ratio(exact, count),
            "where_f1": ratio(2 * both, total + said),
            "what_given_where": ratio(right_colour, both)}
    for transform in MOVES:
        print(transform)
        for selection, r in report.get(transform, {}).items():
            print(f"  {selection:<20s} n={r['n']:<5d} changed {r['changed_accuracy'] or 0:.3f}  "
                  f"exact {r['exact_match'] or 0:.3f}  where-F1 {r['where_f1'] or 0:.3f}  "
                  f"what|where {r['what_given_where'] or 0:.3f}")
    out = pathlib.Path(run_dir) / ("geometry.json" if args.split == "val" else "geometry_train.json")
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
