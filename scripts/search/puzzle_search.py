#!/usr/bin/env python3
"""Find hidden programs of 1-8 actions from three example pairs, and count what each method spends.

    python scripts/search/puzzle_search.py --methods bfs,best --out runs/post2/puzzles_baselines.json
    python scripts/search/puzzle_search.py runs/post2/chain_vae_seed0 --methods beam,latent_beam
    python scripts/search/puzzle_search.py --methods exact_beam --depths 1,2,3,4 --out runs/post2/puzzles_exact_beam.json

Puzzles come from data/puzzles.pt (scripts/puzzles/make_puzzles.py), the same for every method: random
programs applied to grids from held-out episodes, each step changing every example, and for depth
3 and up not reproducible by any program of two actions or fewer. The cost of a
method is its interpreter runs (one action on one grid) and its wall-clock seconds, with a
cap of --budget runs; a method that hits the cap has failed that puzzle.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from src.dreamer.search import methods  # noqa: E402
from src.dreamer.search.interpreter import load_dsl  # noqa: E402
from src.dreamer.search.puzzles import PUZZLE_FILE  # noqa: E402
from src.dreamer.utils import get_device  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", nargs="?")
    parser.add_argument("--methods", default="bfs,best")
    parser.add_argument("--depths", default="1,2,3,4")
    parser.add_argument("--puzzles", type=int, default=20, help="puzzles per depth, from the set")
    parser.add_argument("--puzzle-file", default=PUZZLE_FILE)
    parser.add_argument("--budget", type=int, default=3_000_000)
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--arc3", default="arc3")
    parser.add_argument("--out", default=None, help="default: <run_dir>/puzzles_<methods>.json")
    args = parser.parse_args()

    run, _ = load_dsl(args.arc3)
    puzzle_set = torch.load(args.puzzle_file, weights_only=False)
    model = None
    if any(m in args.methods.split(",") for m in ("beam", "latent_beam")):
        from src.dreamer.inference import load_trained
        model = load_trained(args.run_dir, get_device()).model
        model.device = get_device()
    report = {}
    for depth in (int(d) for d in args.depths.split(",")):
        puzzles = puzzle_set[depth][:args.puzzles]
        for name in args.methods.split(","):
            results = []
            for puzzle in puzzles:
                if name == "bfs":
                    r = methods.breadth_first(puzzle, run, depth, args.budget)
                elif name == "best":
                    r = methods.best_first(puzzle, run, depth, args.budget)
                elif name == "beam":
                    r = methods.model_beam(puzzle, run, model, depth, beam=args.beam)
                elif name == "exact_beam":
                    r = methods.interpreter_beam(puzzle, run, depth, beam=args.beam)
                elif name == "latent_beam":
                    r = methods.latent_beam(puzzle, run, model, depth, beam=args.beam)
                elif name == "random_beam":
                    r = methods.random_beam(puzzle, run, depth, beam=args.beam)
                else:
                    raise SystemExit(f"unknown method {name}")
                r["hidden"] = puzzle["program"]
                results.append(r)
            solved = sum(r["solved"] for r in results) / len(results)
            print(f"depth {depth} {name}: solved {solved:.2f}  median runs {sorted(r['runs'] for r in results)[len(results) // 2]}"
                  f"  mean seconds {sum(r['seconds'] for r in results) / len(results):.1f}", flush=True)
            report[f"{name}_depth{depth}"] = {"solved": solved, "per_puzzle": results}
    out = pathlib.Path(args.out or (pathlib.Path(args.run_dir) / f"puzzles_{args.methods.replace(',', '+')}.json"))
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
