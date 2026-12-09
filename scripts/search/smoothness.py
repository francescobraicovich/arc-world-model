#!/usr/bin/env python3
"""How well does a trained network behave between two real actions? A mixture-fidelity test.

    python scripts/search/smoothness.py runs/post1/chain_seed0 --cases 200

Take a grid and two real actions that differ in one factor (the transform, the
colour function or the selection function) and give different results. Mix the
two actions in the network's action space (a probability vector, lambda on one
and 1 - lambda on the other). The interpreter says what each pure action does, so
the target for the mix is exact: at every cell, probability 1 - lambda on the
first action's colour and lambda on the second's. A network whose action space
is smooth should put its probability on those two colours, in about that
proportion. A network whose rows are isolated points can do anything between
them.

Reported per factor and lambda, over the cells where the two actions disagree:
  kl     KL(target mixture || network), nats per cell (0 is perfect)
  pair   probability the network puts on the two colours the actions can produce
  ratio  of that probability, the share on the second action's colour (ideal: lambda)
and, at lambda 0 and 1, the exact-match rate of the pure actions as a reference.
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
from src.dreamer.inference import TrainedModel  # noqa: E402
from src.dreamer.search.interpreter import load_dsl, pad10  # noqa: E402
from src.dreamer.search.relax import SIZES, soft_predict  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402

LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
FACTORS = {"transform": 2, "colour": 0, "selection": 1}


def collect_cases(dataset, val_indices, factor, count, run, rng):
    """(state, action a, action b, result a, result b) with a and b differing in `factor` only."""
    data, cases, f = dataset.data, [], FACTORS[factor]
    for i in rng.permutation(val_indices):
        if len(cases) >= count:
            break
        h, w = int(data["shape_h"][i]), int(data["shape_w"][i])
        if h * w > 36:
            continue
        a = [int(data["action_colour"][i]), int(data["action_selection"][i]), int(data["action_transform"][i])]
        b = list(a)
        b[f] = int(rng.integers(SIZES[f]))
        if b[f] == a[f]:
            continue
        grid = data["state"][i].numpy()
        ra, rb = run(tuple(a), grid), run(tuple(b), grid)
        if ra is None or rb is None or ra.shape != rb.shape or np.array_equal(ra, rb):
            continue
        cases.append((pad10(data["state"][i]), a, b, pad10(ra), pad10(rb)))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--arc3", default="arc3")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = get_device()
    seed_everything(0)
    rng = np.random.default_rng(0)
    run, _ = load_dsl(args.arc3)
    model = TrainedModel(args.run_dir, device)
    config = model.config
    dataset = ReplayBufferDataset(config["buffer_path"])
    train, val, info = split_dataset(dataset, config["buffer_path"], config["seed"], config["val_fraction"], config["split_dir"])
    train, val, _ = apply_holdout(train, val, config, info)
    model.build(train, info)
    for module in model.stage.modules.values():
        module.requires_grad_(False)

    report = {}
    for factor, f in FACTORS.items():
        cases = collect_cases(dataset, val.indices, factor, args.cases, run, rng)
        states = torch.stack([c[0] for c in cases]).to(device)
        out_a = torch.stack([c[3] for c in cases]).to(device)
        out_b = torch.stack([c[4] for c in cases]).to(device)
        base = [torch.stack([F.one_hot(torch.tensor(c[1][k]), SIZES[k]).float() for c in cases]).to(device) for k in range(3)]
        other = F.one_hot(torch.tensor([c[2][f] for c in cases]), SIZES[f]).float().to(device)
        real = states != -1
        disputed = real & (out_a != out_b)
        report[factor] = {"cases": len(cases)}
        for lam in LAMBDAS:
            soft = [b.clone() for b in base]
            soft[f] = (1 - lam) * base[f] + lam * other
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = soft_predict(model, states, soft)
            p = F.softmax(logits.float(), dim=-1)                             # (N, 10, 10, 12)
            pa = p.gather(-1, (out_a + 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
            pb = p.gather(-1, (out_b + 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
            m = disputed
            entry = {"pair": float((pa + pb)[m].mean())}
            entry["ratio"] = float((pb / (pa + pb).clamp(min=1e-9))[m].mean())
            if 0 < lam < 1:
                entry["kl"] = float(((1 - lam) * torch.log((1 - lam) / pa.clamp(min=1e-9)) + lam * torch.log(lam / pb.clamp(min=1e-9)))[m].mean())
            else:
                target = out_a if lam == 0 else out_b
                pred = logits[..., 1:].argmax(-1)
                entry["exact"] = float(((pred == target) | ~real).flatten(1).all(1).float().mean())
            report[factor][f"{lam}"] = entry
        print(factor, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in report[factor].items() if k != "cases"}, flush=True)
    out = pathlib.Path(args.out) if args.out else pathlib.Path(args.run_dir) / "smoothness.json"
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
