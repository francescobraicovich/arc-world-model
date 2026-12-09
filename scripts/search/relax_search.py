#!/usr/bin/env python3
"""Soft-action relax-and-round: does gradient descent through a trained world model find the action?

    python scripts/search/relax_search.py runs/post1/chain_seed0 --tasks 100

For a one-step task (a few input -> output pairs made by one hidden action) the
action is relaxed from three one-hot choices to three softmax distributions over
the colour, selection and transform functions. The distributions go through the
network's own action embeddings (a probability-weighted mix of the embedding
rows), the network predicts the outputs, and the cross-entropy to the true
outputs is minimised by gradient descent on the logits. The result is rounded to
the most probable function in each factor and checked in the real interpreter.

Reported per network: whether the rounded action reproduces the examples (and
the test), with and without a small local search around it, how the relaxed loss
compares with the loss of the true hard action (a relaxed loss below the true
action's means the optimiser found a point the network likes that is not a real
action), and how close the distributions got to a single choice.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402
from src.dreamer.data.holdout import apply_holdout  # noqa: E402
from src.dreamer.data.metadata import grid_metadata  # noqa: E402
from src.dreamer.inference import TrainedModel  # noqa: E402
from src.dreamer.search.interpreter import load_dsl, pad10  # noqa: E402
from src.dreamer.search.ranking import one_step_tasks  # noqa: E402
from src.dreamer.search.relax import SIZES, grid_ce, latent_predict, row_means, soft_predict  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.3)
    parser.add_argument("--mode", choices=("soft", "latent"), default="soft",
                        help="soft: relax each factor to a distribution over the real rows; "
                             "latent: move a free latent vector and decode it to the nearest real rows")
    parser.add_argument("--neighbours", type=int, default=3, help="latent mode: real rows tried per factor")
    parser.add_argument("--arc3", default="arc3")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = get_device()
    seed_everything(0)
    run, unpad = load_dsl(args.arc3)
    challenges, tasks = one_step_tasks(args.tasks, 0)
    traces = torch.load("data/test-traces.pt", weights_only=False)
    truth = {}
    for r, (key, example) in enumerate(zip(traces["challenge_key"], traces["example_idx"].tolist())):
        if example == 0 and key not in truth:
            truth[key] = (int(traces["action_colour"][r]), int(traces["action_selection"][r]), int(traces["action_transform"][r]))

    model = TrainedModel(args.run_dir, device)
    config = model.config
    dataset = ReplayBufferDataset(config["buffer_path"])
    train, val, info = split_dataset(dataset, config["buffer_path"], config["seed"], config["val_fraction"], config["split_dir"])
    train, _, _ = apply_holdout(train, val, config, info)
    model.build(train, info)
    for module in model.stage.modules.values():
        module.requires_grad_(False)
    rows = row_means(model)

    def fits(action, inputs, outputs):
        return all((lambda o: o is not None and o.shape == tgt.shape and np.array_equal(o, tgt))(run(action, g.numpy()))
                   for g, tgt in zip(inputs, [unpad(o.numpy()) for o in outputs]))

    results = []
    for done, index in enumerate(tasks, start=1):
        n = int(challenges["num_train_examples"][index])
        inputs, outputs = challenges["train_inputs"][index][:n], challenges["train_outputs"][index][:n]
        test_in, test_out = challenges["test_input"][index], challenges["solution"][index]
        key = challenges["keys"][index]
        true_action = truth[key]
        states = torch.stack([pad10(g) for g in inputs]).to(device)       # (n, 10, 10)
        targets = torch.stack([pad10(o) for o in outputs]).to(device)
        R = args.restarts
        state_rows = states.repeat(R, 1, 1)                                  # (R*n, 10, 10)
        target_rows = targets.repeat(R, 1, 1)

        if args.mode == "soft":
            theta = [(0.01 * torch.randn(R, k, device=device)).requires_grad_(True) for k in SIZES]
            predict = lambda params: soft_predict(model, state_rows, [F.softmax(t, dim=-1).repeat_interleave(n, dim=0) for t in params])
        else:
            centre = [m.mean(0, keepdim=True) for m in rows]
            theta = [(c + 0.1 * c.std() * torch.randn(R, c.shape[-1], device=device)).requires_grad_(True) for c in centre]
            predict = lambda params: latent_predict(model, state_rows, [t.repeat_interleave(n, dim=0) for t in params])
        optimiser = torch.optim.Adam(theta, lr=args.lr)
        for _ in range(args.steps):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = predict(theta)
            loss = grid_ce(logits, target_rows).view(R, n).sum(1)             # per restart
            optimiser.zero_grad()
            loss.sum().backward()
            optimiser.step()
        with torch.no_grad():
            final = grid_ce(predict(theta), target_rows).view(R, n).sum(1)
            if args.mode == "soft":
                soft = [F.softmax(t, dim=-1) for t in theta]
            else:  # distance to every real row -> a score that is largest for the nearest row
                soft = [F.softmax(-torch.cdist(t, m) * 10.0, dim=-1) for t, m in zip(theta, rows)]
            hard_true = [F.one_hot(torch.tensor(a), k).float().to(device) for a, k in zip(true_action, SIZES)]
            loss_true = grid_ce(soft_predict(model, states, [h.expand(n, -1) for h in hard_true]), targets).sum().item()
        decoded = torch.stack([s.argmax(-1) for s in soft], dim=1).cpu()      # (R, 3)
        sharpness = torch.stack([s.max(-1).values for s in soft], dim=1).mean().item()
        actions = [tuple(int(x) for x in row) for row in decoded]
        best = int(final.argmin())
        verified = [fits(a, inputs, outputs) for a in actions]
        dsl_calls = len(actions)
        local_hit, local_calls = None, 0
        if not verified[best]:
            if args.mode == "latent":
                # the k real rows nearest to the best restart's latent in each factor, every combination
                near = [torch.cdist(t[best:best + 1].detach(), m).topk(min(args.neighbours, m.shape[0]), largest=False).indices[0].tolist()
                        for t, m in zip(theta, rows)]
                candidates = [(a, b, c) for a in near[0] for b in near[1] for c in near[2] if (a, b, c) != actions[best]]
            else:  # every single-factor change of the rounded action
                candidates = []
                for f, size in enumerate(SIZES):
                    for v in range(size):
                        if v != actions[best][f]:
                            cand = list(actions[best]); cand[f] = v; candidates.append(tuple(cand))
            for cand in candidates:
                local_calls += 1
                if fits(cand, inputs, outputs):
                    local_hit = cand
                    break
        results.append({
            "key": key, "true_action": list(true_action), "restart_actions": [list(a) for a in actions],
            "best_restart_fits": bool(verified[best]), "any_restart_fits": bool(any(verified)),
            "best_restart_is_true": actions[best] == true_action, "local_search_fits": local_hit is not None or bool(verified[best]),
            "local_search_calls": local_calls, "relaxed_loss": float(final[best]), "true_action_loss": loss_true, "sharpness": sharpness})
        if done % 10 == 0:
            r = results
            print(f"{done}/{len(tasks)} best-restart fits {np.mean([x['best_restart_fits'] for x in r]):.3f}  any-restart {np.mean([x['any_restart_fits'] for x in r]):.3f}"
                  f"  with local search {np.mean([x['local_search_fits'] for x in r]):.3f}", flush=True)

    summary = {k: float(np.mean([x[k] for x in results])) for k in ("best_restart_fits", "any_restart_fits", "best_restart_is_true", "local_search_fits", "sharpness")}
    summary["relaxed_loss_below_true"] = float(np.mean([x["relaxed_loss"] < x["true_action_loss"] - 1e-3 for x in results]))
    summary["median_relaxed_loss"] = float(np.median([x["relaxed_loss"] for x in results]))
    summary["median_true_action_loss"] = float(np.median([x["true_action_loss"] for x in results]))
    summary["tasks"] = len(results)
    out = pathlib.Path(args.out) if args.out else pathlib.Path(args.run_dir) / "relax_search.json"
    out.write_text(json.dumps({"summary": summary, "per_task": results}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
