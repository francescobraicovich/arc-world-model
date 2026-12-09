#!/usr/bin/env python3
"""Score the reward head of a run trained on data v2 (arc3 docs/project/plan.md, 7.4, check 2): <run>/eval_reward.json.

    python scripts/evaluate_reward.py runs/v2/reward_head_seed0 --splits val test

On every set (`<file>/<category>/<split>`, as scripts/evaluate_v2.py): the predicted reward against the true one, over
all rows, by outcome (solved, one-colour, no-op, improving, worsening) and by trajectory kind (success, branch, walk),
next to the error of always predicting the training mean. The evaluation file's rewards are computed here, with arc3's
buffer/rewards.py.
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.dreamer.data import ReplayBufferDataset  # noqa: E402
from src.dreamer.evaluation import OUTCOMES, eval_sets, score_reward_set  # noqa: E402
from src.dreamer.inference import load_trained_run  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--checkpoint", help="a file of the run directory instead of the best checkpoint")
    parser.add_argument("--eval-data", default="data/v2_eval.pt", help="the evaluation file ('' for none)")
    parser.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"])
    parser.add_argument("--out", default="eval_reward.json", help="file name inside the run directory")
    args = parser.parse_args()

    started = time.time()
    run = load_trained_run(args.run_dir, get_device(), args.checkpoint)
    config, model = run.config, run.model
    seed_everything(config["seed"])
    if not model.stage.predicts_reward:
        raise SystemExit(f"{args.run_dir} has no reward head")
    arc3 = config.get("arc3_path", "arc3")
    files = {pathlib.Path(config["buffer_path"]).stem: run.dataset.data}
    if args.eval_data:
        files[pathlib.Path(args.eval_data).stem] = ReplayBufferDataset(args.eval_data, rewards=True, arc3=arc3).data
    head = model.stage.modules["reward_head"]
    constant = float(head.mean)
    report = {"run_dir": args.run_dir, "checkpoint": args.checkpoint or model.stage.checkpoint_name,
              "reward_mean": constant, "reward_std": float(head.std), "sets": {}}
    for one in eval_sets(files, args.splits):
        report["sets"][one.name] = score_reward_set(model, one.data, one.indices, constant)
    report["seconds"] = time.time() - started
    path = pathlib.Path(args.run_dir) / args.out
    path.write_text(json.dumps(report, indent=1))

    print(f"reward: training mean {constant:.2f}, std {float(head.std):.2f}; absolute error (always the mean) by outcome")
    print(f"{'set':<30s}{'all':>16s}" + "".join(f"{name:>18s}" for name in OUTCOMES))
    for name, table in report["sets"].items():
        cells = [table["all"]] + [table["by_outcome"][outcome] for outcome in OUTCOMES]
        print(f"{name:<30s}" + "".join(
            f"{c['absolute_error']:>8.1f} ({c['constant_absolute_error']:>5.1f})" if c["n"] else f"{'-':>16s}" for c in cells))
    print(f"\nwrote {path} in {report['seconds']:.0f}s")


if __name__ == "__main__":
    main()
