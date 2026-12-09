#!/usr/bin/env python3
"""Score a trained run on every test the writeup reports, and write <run>/eval.json.

    python scripts/evaluate.py runs/small/chain_seed0
    python scripts/evaluate.py --copy runs/small/copy     # the copy-the-input baseline

One code path scores every model, so no number in the writeup comes from a
metric one arm computes differently from another. The tests:

* **one_step** on three sets. `val` is unseen episodes of seen action triples;
  `val_comp` is unseen episodes of the held-out triples (a combination the model
  never trained on, of colour, selection and transform functions it did); `ood`
  is arc3's synthetic-challenge traces -- a different generator, a 4x4 canvas
  and programs averaging two steps -- which no run trains on.
* **oracle** (chain only): `val` again, with the true colour and/or the true
  mask fed down the chain, which prices each upstream head's mistakes.
* **by_transform** / **by_selection**: changed-cell accuracy and exact match per
  DSL function, on `val` and `val_comp`, which is where the failure modes are.
* **rollout**: each episode replayed from its first grid, feeding the model's
  own prediction back in (metadata recomputed from the predicted grid, never
  read from the buffer). Exact match after h steps, for every h. On `ood`, an
  example's last step is whether the model, given the program, produces the
  right output for the whole task example.
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from src.dreamer.actions import SELECTION_FNS, TRANSFORM_FNS  # noqa: E402
from src.dreamer.config import load_config  # noqa: E402
from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402
from src.dreamer.data.buffer import FLOAT_FIELDS  # noqa: E402
from src.dreamer.data.holdout import apply_holdout  # noqa: E402
from src.dreamer.data.metadata import grid_metadata  # noqa: E402
from src.dreamer.losses.grid import PAD_VALUE  # noqa: E402
from src.dreamer.stages import STAGES  # noqa: E402
from src.dreamer.inference import BATCH, CopyModel, TrainedModel, rows  # noqa: E402
from src.dreamer.trainer import run_epoch  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402

OOD_PATH = "data/test-traces.pt"
ONE_STEP_KEYS = ("cell_accuracy", "copy_accuracy", "changed_accuracy", "exact_match",
                 "color_accuracy", "mask_f1")


def one_step_counts(model, data, indices):
    """Per-row (changed_correct, changed_total, exact) for any model, copy included."""
    out = {"changed_correct": [], "changed_total": [], "cell_correct": [], "cell_total": [],
           "exact": []}
    for start in range(0, len(indices), BATCH):
        batch = rows(data, indices[start:start + BATCH])
        n = len(batch["state"])
        predicted = model.predict_grid(batch)
        state, target = batch["state"].view(n, -1), batch["next_state"].view(n, -1)
        cells = state != PAD_VALUE
        correct = (predicted == target) & cells
        changed = (target != state) & cells
        out["changed_correct"].append((correct & changed).sum(1))
        out["changed_total"].append(changed.sum(1))
        out["cell_correct"].append(correct.sum(1))
        out["cell_total"].append(cells.sum(1))
        out["exact"].append((correct | ~cells).all(1).long())
    return {key: torch.cat(value) for key, value in out.items()}


def summarise(counts, selector=None):
    if selector is not None:
        counts = {key: value[selector] for key, value in counts.items()}
    changed_total = counts["changed_total"].sum().item()
    return {"n": len(counts["exact"]),
            "changed_accuracy": counts["changed_correct"].sum().item() / changed_total
            if changed_total else None,
            "cell_accuracy": counts["cell_correct"].sum().item() / max(counts["cell_total"].sum().item(), 1),
            "exact_match": counts["exact"].float().mean().item() if len(counts["exact"]) else None}


def breakdown(counts, data, indices, field, names):
    actions = data[field][indices]
    return {names[a]: summarise(counts, actions == a) for a in actions.unique().tolist()}


def chains(data, indices, key=None):
    """Split `indices` (buffer order) into episodes whose steps follow on from each other.

    A row continues the previous one when it is the next row of the buffer, its
    state is the previous row's next state, and (for the challenge traces) it
    belongs to the same task example. That is how the generators write them.
    """
    index = torch.tensor(indices)
    state = data["state"][index].view(len(index), -1)
    next_state = data["next_state"][index].view(len(index), -1)
    follows = (index[1:] == index[:-1] + 1) & (state[1:] == next_state[:-1]).all(1)
    if key is not None:
        key = torch.tensor(key)[index]
        follows &= key[1:] == key[:-1]
    starts = torch.cat([torch.tensor([0]), (~follows).nonzero().squeeze(1) + 1, torch.tensor([len(index)])])
    return [indices[a:b] for a, b in zip(starts[:-1].tolist(), starts[1:].tolist())]


def rollout(model, data, episodes, max_horizon):
    """Exact match after h steps of the model's own predictions, for h = 1..max_horizon."""
    episodes = [episode[:max_horizon] for episode in episodes]
    hits = torch.zeros(max_horizon)
    survived = torch.zeros(max_horizon)  # right at every step up to and including h
    totals = torch.zeros(max_horizon)
    final_hits, final_by_length = 0, {}
    for start in range(0, len(episodes), BATCH):
        group = episodes[start:start + BATCH]
        current = data["state"][[episode[0] for episode in group]].long()
        alive = torch.ones(len(group), dtype=torch.bool)  # still matching the truth
        for step in range(max(len(episode) for episode in group)):
            active = [i for i, episode in enumerate(group) if len(episode) > step]
            index = [group[i][step] for i in active]
            batch = rows(data, index)
            batch["state"] = current[active]
            # The predicted grid's own statistics: the buffer's would leak the truth.
            batch.update(grid_metadata(batch["state"]))
            predicted = model.predict_grid(batch)
            truth = batch["next_state"].view(len(index), -1)
            correct = (predicted == truth).all(1)
            hits[step] += correct.sum()
            totals[step] += len(index)
            current = current.clone()
            current[active] = predicted.view(-1, *current.shape[1:])
            alive[active] &= correct
            survived[step] += alive[active].sum()
            for i, ok in zip(active, correct.tolist()):
                if len(group[i]) == step + 1:
                    length = len(group[i])
                    bucket = final_by_length.setdefault(length, [0, 0])
                    bucket[0] += int(ok)
                    bucket[1] += 1
                    final_hits += int(ok)
    return {"exact_by_horizon": [(hits[h] / totals[h]).item() if totals[h] else None
                                 for h in range(max_horizon)],
            "all_steps_exact_by_horizon": [(survived[h] / totals[h]).item() if totals[h] else None
                                           for h in range(max_horizon)],
            "n_by_horizon": totals.long().tolist(),
            "final_exact": final_hits / max(len(episodes), 1),
            "final_exact_by_length": {k: v[0] / v[1] for k, v in sorted(final_by_length.items())},
            "n_by_length": {k: v[1] for k, v in sorted(final_by_length.items())}}


def run_metrics(model, dataset_subset):
    loader = DataLoader(dataset_subset, batch_size=BATCH, shuffle=False)
    metrics, _, _ = run_epoch(model.stage, loader)
    return {key: metrics[key] for key in ONE_STEP_KEYS if key in metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--copy", action="store_true", help="score the copy baseline into run_dir")
    parser.add_argument("--config", default="configs/laptop_scale/chain.yaml",
                        help="with --copy: the config whose split and holdout to use")
    parser.add_argument("--max-horizon", type=int, default=10)
    args = parser.parse_args()

    started = time.time()
    device = get_device()
    model = CopyModel() if args.copy else TrainedModel(args.run_dir, device)
    config = load_config(args.config) if args.copy else model.config
    seed_everything(config["seed"])

    dataset = ReplayBufferDataset(config["buffer_path"])
    train, val, split_info = split_dataset(dataset, config["buffer_path"], config["seed"],
                                           config["val_fraction"], config["split_dir"])
    train, val, val_comp = apply_holdout(train, val, config, split_info)
    ood = ReplayBufferDataset(OOD_PATH)
    if not args.copy:
        model.build(train, split_info)

    sets = {"val": (dataset.data, val.indices), "val_comp": (dataset.data, val_comp.indices),
            "ood": (ood.data, list(range(len(ood))))}
    report = {"model": model.name, "run_dir": args.run_dir,
              "epoch": getattr(model, "trained_epoch", None), "one_step": {}}

    counts = {}
    for name, (data, indices) in sets.items():
        counts[name] = one_step_counts(model, data, indices)
        summary = summarise(counts[name])
        if not args.copy:
            subset = Subset(dataset if data is dataset.data else ood, indices)
            summary.update(run_metrics(model, subset))
        report["one_step"][name] = summary
        print(f"{name:<9s} " + "  ".join(f"{k} {v:.4f}" for k, v in summary.items()
                                         if isinstance(v, float)))

    if model.name == "world_model":
        report["oracle"] = {}
        for oracle in (("colour",), ("mask",), ("colour", "mask")):
            model.stage.oracle = oracle
            label = "+".join(oracle)
            report["oracle"][label] = {
                "val": summarise(one_step_counts(model, *sets["val"])),
                "val_comp": summarise(one_step_counts(model, *sets["val_comp"]))}
            print(f"oracle {label:<12s} val changed "
                  f"{report['oracle'][label]['val']['changed_accuracy']:.4f}")
        model.stage.oracle = ()

    report["by_transform"] = {name: breakdown(counts[name], *sets[name], "action_transform",
                                              TRANSFORM_FNS) for name in sets}
    report["by_selection"] = {name: breakdown(counts[name], *sets[name], "action_selection",
                                              SELECTION_FNS) for name in sets}

    # Rollouts: whole validation episodes, and whole challenge examples.
    val_episodes = chains(dataset.data, sorted(val.indices))
    # One integer per task example, so consecutive rows of two examples never chain.
    example_ids = {}
    example = [example_ids.setdefault((k, e), len(example_ids))
               for k, e in zip(ood.data["challenge_key"], ood.data["example_idx"].tolist())]
    ood_episodes = chains(ood.data, list(range(len(ood))), key=example)
    report["rollout"] = {"val": rollout(model, dataset.data, val_episodes, args.max_horizon),
                         "ood": rollout(model, ood.data, ood_episodes, args.max_horizon)}
    for name, result in report["rollout"].items():
        curve = " ".join(f"{x:.3f}" for x in result["exact_by_horizon"] if x is not None)
        print(f"rollout {name:<4s} exact by horizon: {curve}")

    report["seconds"] = time.time() - started
    out = pathlib.Path(args.run_dir) / "eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out} in {report['seconds']:.0f}s")


if __name__ == "__main__":
    main()
