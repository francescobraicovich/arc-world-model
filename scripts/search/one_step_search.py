#!/usr/bin/env python3
"""Can you search with it? Rank all 2,484 actions on one-step synthetic ARC tasks.

    python scripts/search/one_step_search.py runs/small/chain_seed0 [--tasks 300] [--arc3 arc3]

Each task is a few (input, output) pairs made by one hidden action, plus a test
input. The model scores every action by the log-likelihood it gives the true
outputs, summed over the task's training pairs; the actions are then tried in
that order **in the real DSL** (arc3) until one reproduces every training pair.
Reported: how many DSL calls that took, and whether the first action that fits
also gets the held-out test output right.

Two rankings are scored the same way for reference: the actions in order of how
often they occur in the training buffer (a prior that ignores the grids), and a
random order. Without a ranking, a search tries actions until one fits; the
model is worth exactly the calls it saves.

Writes <run>/search.json; `--prior-only` writes the two reference rankings to
runs/post1/search_reference.json.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from src.dreamer.actions import TRANSFORM_FNS  # noqa: E402
from src.dreamer.data.buffer import renumber_old_selections  # noqa: E402
from src.dreamer.inference import load_trained  # noqa: E402
from src.dreamer.search.interpreter import ACTIONS, NUM_S, NUM_T, load_dsl  # noqa: E402
from src.dreamer.search.ranking import MOVES, evaluate_ranking, model_scores, one_step_tasks, summarise  # noqa: E402
from src.dreamer.utils import get_device  # noqa: E402

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", nargs="?")
    parser.add_argument("--tasks", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arc3", default="arc3")
    parser.add_argument("--prior-only", action="store_true")
    args = parser.parse_args()

    run, unpad = load_dsl(args.arc3)
    challenges, tasks = one_step_tasks(args.tasks, args.seed)
    max_calls = len(ACTIONS)

    if args.prior_only:
        buffer = renumber_old_selections(torch.load("data/rb_mixed20000010_default.pt", weights_only=True))
        joint = (buffer["action_colour"] * NUM_S + buffer["action_selection"]) * NUM_T \
            + buffer["action_transform"]
        frequency = torch.bincount(joint, minlength=len(ACTIONS)).float()
        generator = torch.Generator().manual_seed(args.seed)
        rankings = {"prior": lambda: torch.argsort(
                        frequency + torch.rand(len(ACTIONS), generator=generator) * 0.5, descending=True),
                    "random": lambda: torch.randperm(len(ACTIONS), generator=generator)}
    else:
        model = load_trained(args.run_dir, get_device()).model

    results = {}
    for done, index in enumerate(tasks, start=1):
        n = int(challenges["num_train_examples"][index])
        inputs = challenges["train_inputs"][index][:n]
        outputs = challenges["train_outputs"][index][:n]
        test_input, solution = challenges["test_input"][index], challenges["solution"][index]
        if args.prior_only:
            orders = {name: make() for name, make in rankings.items()}
        else:
            orders = {"model": torch.argsort(model_scores(model, inputs, outputs), descending=True)}
        for name, order in orders.items():
            result = evaluate_ranking(order, inputs, outputs, test_input, solution, run, unpad, max_calls)
            result["transform"] = TRANSFORM_FNS[challenges["hidden_transform"][index]]
            results.setdefault(name, []).append(result)
        if done % 50 == 0:
            print(f"{done}/{len(tasks)} " + "  ".join(
                f"{k}: median calls {summarise(v)['median_calls']}, solved {summarise(v)['solved']:.3f}"
                for k, v in results.items()), flush=True)

    report = {name: summarise(value) for name, value in results.items()}
    for name, value in results.items():
        moves = [r for r in value if r["transform"] in MOVES]
        others = [r for r in value if r["transform"] not in MOVES]
        report[name]["moves"] = summarise(moves) if moves else None
        report[name]["recolourings"] = summarise(others) if others else None
        report[name]["per_task"] = value
    report["tasks_seed"] = args.seed
    out = (pathlib.Path("runs/post1/search_reference.json") if args.prior_only
           else pathlib.Path(args.run_dir) / "search.json")
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
