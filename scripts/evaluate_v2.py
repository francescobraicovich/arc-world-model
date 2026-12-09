#!/usr/bin/env python3
"""Score a run trained on data v2 on every category, and write <run>/eval_v2.json.

    python scripts/evaluate_v2.py runs/small/v2_supervised_compositional
    python scripts/evaluate_v2.py runs/small/v2_supervised_compositional --checkpoint snapshot_rows50000.pth --out eval_rows50000.json

Sets are `<file>/<category>/<split>` (src/dreamer/evaluation.py): the random and re-ARC rows of the training file's
validation split (add `--splits val test` for the test split too), and the real ARC rows of the evaluation file.
Each is scored on seen triples, and on the held-out triples when the run uses compositional embeddings, with the copy
baseline beside it, and by rollouts of the success programs.
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.dreamer.actions import NUM_S, NUM_T  # noqa: E402
from src.dreamer.data import ReplayBufferDataset  # noqa: E402
from src.dreamer.data.holdout import triple_ids  # noqa: E402
from src.dreamer.evaluation import eval_sets, evaluate  # noqa: E402
from src.dreamer.inference import CopyModel, load_trained_run  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--checkpoint", help="a file of the run directory instead of the best checkpoint")
    parser.add_argument("--eval-data", default="data/v2_eval.pt", help="the evaluation file ('' for none)")
    parser.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"])
    parser.add_argument("--max-horizon", type=int, default=10)
    parser.add_argument("--resamples", type=int, default=300, help="bootstrap resamples for the intervals")
    parser.add_argument("--out", default="eval_v2.json", help="file name inside the run directory")
    args = parser.parse_args()

    started = time.time()
    device = get_device()
    run = load_trained_run(args.run_dir, device, args.checkpoint)
    config, model = run.config, run.model
    seed_everything(config["seed"])
    if not run.dataset.is_v2:
        raise SystemExit(f"{config['buffer_path']} is not a data v2 file; use scripts/evaluate.py")

    files = {pathlib.Path(config["buffer_path"]).stem: run.dataset.data}
    if args.eval_data:
        evaluation = ReplayBufferDataset(args.eval_data)
        if not evaluation.is_v2:
            raise SystemExit(f"{args.eval_data} is not a data v2 file")
        files[pathlib.Path(args.eval_data).stem] = evaluation.data
    sets = eval_sets(files, args.splits)

    data = run.dataset.data
    seen = set(triple_ids(data, NUM_S, NUM_T)[run.train.indices].tolist())
    heldout = set(json.loads(pathlib.Path(run.split_info["holdout_file"]).read_text())["heldout_triples"])
    score_heldout = not model.stage.holistic
    print(f"{args.run_dir}: {len(seen)} seen triples, {len(heldout)} held out "
          f"({'scored' if score_heldout else 'not scored: holistic embeddings'}), {len(sets)} sets")

    report = evaluate(model, CopyModel(), sets, seen, heldout, score_heldout, args.max_horizon, args.resamples)
    report.update({"run_dir": args.run_dir, "checkpoint": args.checkpoint or model.stage.checkpoint_name,
                   "epoch": getattr(model, "trained_epoch", None), "stage": model.name,
                   "action_embedding": config.get("action_embedding", "compositional"),
                   "loss_weights": config.get("loss_weights"), "splits": args.splits,
                   "seen_triples": len(seen), "heldout_triples": len(heldout), "seconds": time.time() - started})
    path = pathlib.Path(args.run_dir) / args.out
    path.write_text(json.dumps(report, indent=1))

    def cell(table, triple, rows, key="exact_match"):
        value = table.get(triple, {}).get(rows, {}).get(key)
        return f"{value:.3f}" if isinstance(value, float) else "  -  "

    print(f"\n{'set':<34s}{'n':>7s} {'exact(all)':>11s} {'exact(chg)':>11s} {'changed':>9s} {'copy(chg)':>10s} {'heldout(chg)':>13s}")
    for name, tables in report["sets"].items():
        t, c = tables["model"], tables["copy"]
        print(f"{name:<34s}{t['seen']['all'].get('n', 0):>7d} {cell(t, 'seen', 'all'):>11s} {cell(t, 'seen', 'changing'):>11s} "
              f"{cell(t, 'seen', 'changing', 'changed_accuracy'):>9s} {cell(c, 'seen', 'changing'):>10s} "
              f"{cell(t, 'heldout', 'changing'):>13s}")
    print("\nrollout exact (seen), h = 1 / 3 / 6 / 10")
    for name, tables in report["rollout"].items():
        curve = tables["model"].get("seen", {}).get("exact_by_horizon", [])
        picks = [curve[h - 1] if len(curve) >= h and curve[h - 1] is not None else None for h in (1, 3, 6, 10)]
        print(f"  {name:<32s}" + " ".join(f"{x:.3f}" if x is not None else "  -  " for x in picks))
    print(f"\nwrote {path} in {report['seconds']:.0f}s")


if __name__ == "__main__":
    main()
