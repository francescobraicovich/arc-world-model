#!/usr/bin/env python3
"""Recall@K of gradient-through-the-network action proposals on one-step tasks.

    python scripts/search/proposal_recall.py runs/post1/chain_seed0 --task-start 0 --task-stop 100 \\
        --settings "start=diverse,steps=30" "start=centroid,steps=150"

For each one-step task the proposals (src/dreamer/search/proposals.py) give an ordered list of
100 real actions. Recall@K is the share of tasks whose first K actions contain one that
reproduces every training pair in the real interpreter. Two baselines come with it:

  chance      exact probability that K random distinct actions contain a fitting one, from the
              number of the 2,484 actions that fit each task (enumerated once, cached);
  model top-K the network's own ranking of all 2,484 actions by log-likelihood of the pairs.

Every setting is also costed: real actions tried, seconds in the gradient phase (on the GPU),
in snapping and re-scoring (GPU) and in the interpreter (CPU), and network passes (a forward
over one grid; a gradient step counts 3, see proposals.py).

Settings that share a start and an objective share one gradient run per task (the end points
after 10, 30 or 150 steps are snapshots of one trajectory, and fewer restarts are the leading
ones), which is cheap for tuning. Their gradient seconds are then those of the longest run;
`standalone` in the output says whether a setting's seconds are those of a run of its own.
"""
import argparse
import json
import os
import pathlib
import platform
import sys
import time
from dataclasses import asdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402
from src.dreamer.data.holdout import apply_holdout  # noqa: E402
from src.dreamer.inference import TrainedModel  # noqa: E402
from src.dreamer.search.interpreter import load_dsl, pad10  # noqa: E402
from src.dreamer.search.proposals import (LIST_LENGTH, Settings, chance_recall, fits, fitting_actions,  # noqa: E402
                                          freeze, gradient_passes, list_candidates, search_latents,
                                          synchronise)
from src.dreamer.search.ranking import model_scores, one_step_tasks  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402

REPORTED_K = (1, 8, 16, 35, 64, 100)
POOL = 300  # one-step tasks that exist: [:100] is reported, [100:300] is for choosing settings


def load_fitting_cache(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save_fitting_cache(path, cache):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(cache))
    os.replace(temporary, path)


def task_arrays(challenges, index):
    n = int(challenges["num_train_examples"][index])
    return challenges["train_inputs"][index][:n], challenges["train_outputs"][index][:n]


def recall_curve(first_fits):
    """Recall@K for K = 1..LIST_LENGTH from each task's rank of its first fitting action (None = never)."""
    return [float(np.mean([r is not None and r <= k for r in first_fits])) for k in range(1, LIST_LENGTH + 1)]


def median(values):
    return float(np.median(values))


def summarise(records):
    curve = recall_curve([r["first_fit"] for r in records])
    return {"recall": curve, "recall_at": {str(k): curve[k - 1] for k in REPORTED_K}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--settings", nargs="+", required=True,
                        help="each like 'start=diverse,objective=cross_entropy,snapping=euclidean,steps=30,restarts=8,rescore=0'")
    parser.add_argument("--task-start", type=int, default=0)
    parser.add_argument("--task-stop", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fitting-cache", default="runs/post2/fitting_actions.json")
    parser.add_argument("--arc3", default="arc3")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = get_device()
    seed_everything(args.seed)
    run, unpad = load_dsl(args.arc3)
    challenges, picked = one_step_tasks(POOL, 0)
    assert len(picked) == POOL, f"only {len(picked)} one-step tasks"
    assert picked[:100] == one_step_tasks(100, 0)[1], "tasks [:100] differ from the earlier relax experiment's"
    tasks = picked[args.task_start:args.task_stop]
    settings = [Settings.parse(text) for text in args.settings]

    cache_path = pathlib.Path(args.fitting_cache)
    cache = load_fitting_cache(cache_path)
    missing = [i for i in tasks if challenges["keys"][i] not in cache]
    if missing:
        began = time.time()
        for index in missing:
            inputs, outputs = task_arrays(challenges, index)
            cache[challenges["keys"][index]] = fitting_actions(run, unpad, inputs, outputs)
        save_fitting_cache(cache_path, cache)
        print(f"enumerated all 2,484 actions on {len(missing)} tasks in {time.time() - began:.0f} s", flush=True)
    counts = [len(cache[challenges["keys"][i]]) for i in tasks]
    chance = [chance_recall(counts, k) for k in range(1, LIST_LENGTH + 1)]
    print("chance recall@K " + "  ".join(f"{k}: {chance[k - 1]:.3f}" for k in REPORTED_K), flush=True)

    model = TrainedModel(args.run_dir, device)
    config = model.config
    dataset = ReplayBufferDataset(config["buffer_path"])
    train, val, info = split_dataset(dataset, config["buffer_path"], config["seed"], config["val_fraction"], config["split_dir"])
    train, _, _ = apply_holdout(train, val, config, info)
    model.build(train, info)
    freeze(model)

    groups = {}
    for s in settings:
        groups.setdefault((s.start, s.objective, s.learning_rate), []).append(s)
    standalone = {s.name: len({(t.steps, t.restarts) for t in groups[(s.start, s.objective, s.learning_rate)]}) == 1
                  for s in settings}

    def propose_group(group, states, targets, generator_seed):
        found = search_latents(model, states, targets, group[0].start, group[0].objective,
                               max(s.restarts for s in group), {s.steps for s in group}, group[0].learning_rate,
                               torch.Generator().manual_seed(generator_seed))
        return {s.name: (found[s.steps]["seconds"], list_candidates(model, states, targets, found[s.steps], s)) for s in group}

    # One untimed pass so that CUDA start-up and kernel selection are not charged to the first task.
    inputs, outputs = task_arrays(challenges, tasks[0])
    states, targets = (torch.stack([pad10(g) for g in grids]).to(device) for grids in (inputs, outputs))
    model_scores(model, inputs, outputs)
    for group in groups.values():
        propose_group(group, states, targets, 0)

    topk_records = []
    records = {s.name: [] for s in settings}
    for done, index in enumerate(tasks, start=1):
        key = challenges["keys"][index]
        inputs, outputs = task_arrays(challenges, index)
        examples = len(inputs)
        states, targets = (torch.stack([pad10(g) for g in grids]).to(device) for grids in (inputs, outputs))
        fitting = set(cache[key])

        synchronise(device)
        began = time.perf_counter()
        scores = model_scores(model, inputs, outputs)
        synchronise(device)
        order = scores.argsort(descending=True, stable=True)
        position = torch.empty(len(scores), dtype=torch.long)
        position[order] = torch.arange(len(scores))
        top_rank = int(position[sorted(fitting)].min()) + 1 if fitting else None
        topk_records.append({"key": key, "first_fit": top_rank, "seconds": time.perf_counter() - began,
                             "passes": len(scores) * examples})

        for group in groups.values():
            proposed = propose_group(group, states, targets, args.seed * 1000 + index)
            for s in group:
                gradient_seconds, listed = proposed[s.name]
                began = time.perf_counter()
                tried, first = 0, None
                for action in listed["actions"]:
                    tried += 1
                    if fits(run, unpad, action, inputs, outputs):
                        first = tried
                        break
                interpreter_seconds = time.perf_counter() - began
                assert (first is not None) == any(a in fitting for a in listed["actions"]), "interpreter and enumeration disagree"
                records[s.name].append({
                    "key": key, "first_fit": first, "tried": tried, "gradient_seconds": gradient_seconds,
                    "snap_seconds": listed["seconds"], "interpreter_seconds": interpreter_seconds,
                    "passes": gradient_passes(s, examples) + listed["passes"],
                    "distinct_first_actions": len(set(listed["first_actions"])), "actions": listed["actions"]})
        if done % 10 == 0 or done == len(tasks):
            line = f"{done}/{len(tasks)} model top-8 {np.mean([r['first_fit'] is not None and r['first_fit'] <= 8 for r in topk_records]):.3f}"
            for s in settings:
                r = records[s.name]
                line += f" | {s.name} @8 {np.mean([x['first_fit'] is not None and x['first_fit'] <= 8 for x in r]):.3f} @100 {np.mean([x['first_fit'] is not None for x in r]):.3f}"
            print(line, flush=True)

    result = {
        "network": args.run_dir, "tasks": [args.task_start, args.task_stop], "task_count": len(tasks),
        "hardware": {"gpu": torch.cuda.get_device_name() if device.type == "cuda" else "none", "device": str(device),
                     "host": platform.node(), "cpu": platform.processor() or platform.machine()},
        "conventions": {"passes": "network forwards over one grid; a gradient step is 3 (forward plus backward as two); "
                                  "a re-scored candidate is 1; model top-K is 2,484 per example",
                        "tried": "real actions run in the interpreter until the first that fits, at most 100",
                        "seconds": "gradient: GPU, from the starting points to the end point; snap: ranking 2,484 actions "
                                   "and re-scoring on the GPU; interpreter: CPU, until the first fit"},
        "chance": {"recall": chance, "recall_at": {str(k): chance[k - 1] for k in REPORTED_K},
                   "fitting_actions_median": median(counts), "fitting_actions_mean": float(np.mean(counts))},
        "model_topk": {**summarise(topk_records), "median_seconds": median([r["seconds"] for r in topk_records]),
                       "passes_median": median([r["passes"] for r in topk_records]), "per_task": topk_records},
        "settings": {},
    }
    for s in settings:
        r = records[s.name]
        result["settings"][s.name] = {
            "settings": asdict(s), "standalone": standalone[s.name], **summarise(r),
            "median_tried": median([x["tried"] for x in r]),
            "median_gradient_seconds": median([x["gradient_seconds"] for x in r]),
            "median_snap_seconds": median([x["snap_seconds"] for x in r]),
            "median_interpreter_seconds": median([x["interpreter_seconds"] for x in r]),
            "median_passes": median([x["passes"] for x in r]),
            "mean_distinct_first_actions": float(np.mean([x["distinct_first_actions"] for x in r])), "per_task": r}
    out = pathlib.Path(args.out) if args.out else pathlib.Path(args.run_dir) / "proposal_recall.json"
    out.write_text(json.dumps(result))

    print(f"\n{args.run_dir}: recall@K over tasks {args.task_start}:{args.task_stop}")
    print(f"{'':58s}" + "".join(f"{k:>7d}" for k in REPORTED_K))
    rows = [("chance", chance)] + [("model top-K", result["model_topk"]["recall"])] + [(s.name, result["settings"][s.name]["recall"]) for s in settings]
    for name, curve in rows:
        print(f"{name:58s}" + "".join(f"{curve[k - 1]:7.3f}" for k in REPORTED_K))


if __name__ == "__main__":
    main()
