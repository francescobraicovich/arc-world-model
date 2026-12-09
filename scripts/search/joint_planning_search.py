#!/usr/bin/env python3
"""Find hidden programs by optimising all their action latents jointly through a differentiable rollout.

    python scripts/search/joint_planning_search.py runs/post1/chain_seed0 --depths 2,3 --puzzles 20

For each puzzle (three example pairs made by one hidden program of K actions) the latents of K action
triples are optimised so that the world model's K-step rollout from each example input matches its
output (src/dreamer/search/joint_planning.py). Each step is snapped to its nearest real actions and the
candidate programs are verified in the interpreter. Lengths 2 to K are tried, shortest first, on the
its own budget of interpreter runs per length. Reported per depth: the solved share, the lengths of the programs
found, the interpreter runs, wall-clock seconds (with the GPU), and the network cost in grids pushed
through the network. Output: <run_dir>/joint_planning.json unless --out is given.
"""
import argparse
import json
import pathlib
import platform
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from src.dreamer.inference import load_trained  # noqa: E402
from src.dreamer.search.interpreter import load_dsl  # noqa: E402
from src.dreamer.search.joint_planning import joint_plan, program_losses  # noqa: E402
from src.dreamer.search.puzzles import PUZZLE_FILE  # noqa: E402
from src.dreamer.search.relax import row_means  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--depths", default="2,3")
    parser.add_argument("--puzzles", type=int, default=20, help="puzzles per depth, from the set")
    parser.add_argument("--puzzle-file", default=PUZZLE_FILE)
    parser.add_argument("--min-length", type=int, default=2)
    parser.add_argument("--restarts", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--mode", choices=("soft", "straight_through"), default="soft")
    parser.add_argument("--sharpness", type=float, default=0.0, help="weight of the entropy of intermediate grids")
    parser.add_argument("--neighbours", type=int, default=8, help="real actions kept per step and restart")
    parser.add_argument("--per-restart", type=int, default=64, help="candidate programs kept per restart")
    parser.add_argument("--rerank", action="store_true", help="order candidates by the network's own rollout before the interpreter")
    parser.add_argument("--budget", type=int, default=1600, help="interpreter runs allowed per puzzle and program length")
    parser.add_argument("--warm-restarts", type=int, default=0, help="restarts that start at a program the network builds greedily")
    parser.add_argument("--greedy-restarts", type=int, default=8)
    parser.add_argument("--greedy-iterations", type=int, default=100)
    parser.add_argument("--vae-start", choices=("prior", "rows"), default="prior",
                        help="starts of VAE networks: the prior N(0, I), or a real row plus noise as for plain networks")
    parser.add_argument("--arc3", default="arc3")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="default: <run_dir>/joint_planning.json")
    args = parser.parse_args()

    device = get_device()
    seed_everything(args.seed)
    run, _ = load_dsl(args.arc3)
    puzzle_set = torch.load(args.puzzle_file, weights_only=False)
    model = load_trained(args.run_dir, device).model
    model.device = device
    rows = row_means(model)
    hardware = torch.cuda.get_device_name() if device.type == "cuda" else platform.processor() or str(device)
    report = {"hardware": hardware, "arguments": vars(args)}
    for depth in (int(d) for d in args.depths.split(",")):
        results = []
        for index, puzzle in enumerate(puzzle_set[depth][:args.puzzles]):
            result = joint_plan(puzzle, run, model, depth, args.min_length, args.restarts, args.iterations, args.lr,
                                args.mode, args.sharpness, neighbours=args.neighbours, per_restart=args.per_restart,
                                rerank=args.rerank, budget=args.budget, warm_restarts=args.warm_restarts,
                                greedy_restarts=args.greedy_restarts, greedy_iterations=args.greedy_iterations,
                                vae_prior=args.vae_start == "prior",
                                seed=args.seed + index)
            result["hidden"] = puzzle["program"]
            # For the analysis only, not part of the search: the network's own loss on the hidden program.
            result["hidden_loss"] = float(program_losses(model, rows, puzzle, [puzzle["program"]])[0])
            results.append(result)
            print(f"depth {depth} puzzle {index}: found {result['found_length']} runs {result['runs']} "
                  f"seconds {result['seconds']:.1f}", flush=True)
        lengths = [r["found_length"] for r in results if r["found"]]
        solved = sum(r["solved"] for r in results) / len(results)
        print(f"depth {depth}: solved {solved:.2f}  found lengths {sorted(lengths)}  "
              f"median runs {statistics.median(r['runs'] for r in results):.0f}  "
              f"median seconds {statistics.median(r['seconds'] for r in results):.1f} ({hardware})  "
              f"median grid forwards {statistics.median(r['grid_forwards'] for r in results):.0f}", flush=True)
        report[f"joint_depth{depth}"] = {"solved": solved, "per_puzzle": results}
    out = pathlib.Path(args.out or pathlib.Path(args.run_dir) / "joint_planning.json")
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
