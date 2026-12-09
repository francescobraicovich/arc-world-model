#!/usr/bin/env python3
"""Score a run on 50-step rollouts and write <run>/eval_deep.json (src/dreamer/deep_rollout.py).

    python scripts/evaluate_deep_rollouts.py runs/v2/supervised_compositional_seed0
    python scripts/evaluate_deep_rollouts.py runs/v2/supervised_compositional_seed0 --checkpoint snapshot_rows5000000.pth --out eval_deep_rows5000000.json
    python scripts/evaluate_deep_rollouts.py runs/small/v2_supervised_compositional --check-stored

The programs are in data/v2_rollout50.pt (`scripts/build_deep_rollouts.py`), the same for every run. A holistic run
is scored on the `seen` programs only. `--check-stored` first replays the stored success programs of the training file's
validation split through this code and compares the open-loop exact match with the run's eval_v2.json, which scored
the same programs another way: the two must agree.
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
from src.dreamer.data.holdout import triple_ids  # noqa: E402
from src.dreamer.deep_rollout import HORIZONS_PRINTED, programs_from_rows, rollout_programs, summarise_rollouts  # noqa: E402
from src.dreamer.evaluation import select, success_episodes  # noqa: E402
from src.dreamer.inference import load_trained_run  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402


def check_stored(run, stored_report, limit=2000):
    """Replay the stored success programs of the validation split; the difference to the stored exact-by-horizon."""
    data = run.dataset.data
    worst = 0.0
    for category in ("random", "rearc"):
        name = f"{pathlib.Path(run.config['buffer_path']).stem}/{category}/val"
        episodes = success_episodes(data, select(data, category, "val"))
        if not episodes:
            continue
        programs = programs_from_rows(data, episodes, 10)
        scores = rollout_programs(run.model, programs, 10)
        mine = summarise_rollouts({k: v for k, v in scores.items() if k == "open_exact"}, programs["length"].numpy(), 10, 0)["open_exact"]
        stored = stored_report["rollout"][name]["model"]["any"]["exact_by_horizon"]
        gap = max(abs(a - b) for a, b in zip(mine, stored) if a is not None and b is not None)
        worst = max(worst, gap)
        print(f"  {name}: {len(episodes)} programs; open-loop exact by step {[round(x, 4) for x in mine]}")
        print(f"  {'':{len(name)}}  stored (eval_v2.json)         {[round(x, 4) for x in stored]}   largest difference {gap:.5f}")
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--checkpoint", help="a file of the run directory instead of the best checkpoint")
    parser.add_argument("--programs", default="data/v2_rollout50.pt")
    parser.add_argument("--max-horizon", type=int, default=50)
    parser.add_argument("--resamples", type=int, default=100)
    parser.add_argument("--out", default="eval_deep.json", help="file name inside the run directory")
    parser.add_argument("--check-stored", action="store_true", help="check this code against the stored rollouts first")
    args = parser.parse_args()

    started = time.time()
    device = get_device()
    run = load_trained_run(args.run_dir, device, args.checkpoint)
    model, config = run.model, run.config
    seed_everything(config["seed"])
    holistic = model.stage.holistic

    if args.check_stored:
        stored = json.loads((pathlib.Path(args.run_dir) / "eval_v2.json").read_text())
        print("check against the stored rollouts:")
        worst = check_stored(run, stored)
        print(f"largest difference {worst:.5f}")
        if worst > 2e-3:
            raise SystemExit("the open-loop code does not reproduce the stored rollouts")

    file = torch.load(args.programs, weights_only=False)
    seen = set(triple_ids(run.dataset.data, NUM_S, NUM_T)[run.train.indices].tolist())
    report = {"run_dir": args.run_dir, "checkpoint": args.checkpoint or model.stage.checkpoint_name,
              "epoch": getattr(model, "trained_epoch", None), "stage": model.name, "programs_file": args.programs,
              "programs_meta": file["meta"], "sets": {}}
    for name, families in file["programs"].items():
        report["sets"][name] = {}
        for family in ("seen", "any"):
            if family == "any" and holistic:
                continue
            programs = families[family]
            if family == "seen":
                used = set(triple_ids({"action_colour": programs["actions"][..., 0], "action_selection": programs["actions"][..., 1],
                                       "action_transform": programs["actions"][..., 2]}, NUM_S, NUM_T).flatten().tolist())
                outside = used - seen - {int(triple_ids({"action_colour": torch.tensor(0), "action_selection": torch.tensor(0),
                                                         "action_transform": torch.tensor(0)}, NUM_S, NUM_T))}
                if outside:
                    print(f"  warning: {len(outside)} triples of the `seen` programs are not seen rows of this run")
            scores = rollout_programs(model, programs, args.max_horizon)
            report["sets"][name][family] = summarise_rollouts(scores, programs["length"].numpy(), args.max_horizon, args.resamples)
            print(f"  {name} / {family}: {len(programs['length'])} programs  ({time.time() - started:.0f}s)")
    report["seconds"] = time.time() - started
    path = pathlib.Path(args.run_dir) / args.out
    path.write_text(json.dumps(report, indent=1))

    def at(series, h):
        value = series[h - 1] if len(series) >= h else None
        return f"{value:.3f}" if isinstance(value, float) else "  -  "

    for name, families in report["sets"].items():
        for family, table in families.items():
            print(f"\n{name} / {family}   step:" + "".join(f"{h:>8d}" for h in HORIZONS_PRINTED))
            for label, key in (("loss, open loop", "open_loss"), ("loss, teacher forced", "forced_loss"),
                               ("exact, open loop", "open_exact"), ("exact, teacher forced", "forced_exact"),
                               ("cells, open loop", "open_cells"), ("exact, copy", "copy_exact")):
                print(f"  {label:<26s}" + "".join(f"{at(table[key], h):>8s}" for h in HORIZONS_PRINTED))
    print(f"\nwrote {path} in {report['seconds']:.0f}s")


if __name__ == "__main__":
    main()
