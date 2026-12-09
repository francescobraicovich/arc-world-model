#!/usr/bin/env python3
"""Beam search whose candidate actions are gradient proposals through the world model, on the puzzle suite.

    python scripts/search/proposal_beam_search.py runs/post2/chain_vae_seed0 --depths 2,3 --puzzles 50 \\
        --methods proposal_beam,proposal_beam_rescored,network_ranked_beam --puzzle-file data/puzzle_suite.pt
    python scripts/search/proposal_beam_search.py --make-tuning-set data/puzzle_tuning_set.pt   # fresh puzzles, not in any suite

Methods (src/dreamer/search/proposal_beam.py): proposal_beam, proposal_beam_rescored (the hybrid) and
network_ranked_beam (a baseline for the gradient: the network's own top candidates, no gradient).
Each puzzle costs interpreter runs, network passes (a forward over one grid is 1, a gradient step 3) and
seconds, split into candidate generation (GPU) and the rest (CPU). Output, one file per method:
<run_dir>/<method><suffix>.json with the keys <method>_depth<d> -> {"solved", "per_puzzle"} as the controls'
files in runs/post2/puzzle_suite_*.json have them, plus the hardware and the arguments.
"""
import argparse
import json
import pathlib
import platform
import statistics
import sys
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from src.dreamer.search.interpreter import load_dsl  # noqa: E402
from src.dreamer.search.proposal_beam import METHODS, Proposer, chooser, proposal_beam_search  # noqa: E402
from src.dreamer.search.proposals import freeze  # noqa: E402
from src.dreamer.utils import get_device  # noqa: E402

TUNING_SEED = 20261110  # not 0 (training buffers), 20261026 (the suite), 20261101 (the irreducible suite)


def hardware(device):
    cpu = platform.processor()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"gpu": torch.cuda.get_device_name() if device.type == "cuda" else "none", "device": str(device),
            "cpu": cpu, "host": platform.node()}


def make_tuning_set(path):
    """Twenty fresh puzzles per hidden depth 3 to 6 by the suite's own generator and filters, with a seed of their own."""
    import make_puzzle_suite
    make_puzzle_suite.SUITE_SEED = TUNING_SEED
    make_puzzle_suite.generate(SimpleNamespace(depths="3,4,5,6", count=20, workers=16, training_buffer=None, out=path))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", nargs="?")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--depths", default="2,3,4,5,6")
    parser.add_argument("--puzzles", type=int, default=50, help="puzzles per depth, the first ones of the set")
    parser.add_argument("--puzzle-file", default="data/puzzle_suite.pt")
    parser.add_argument("--count", type=int, default=64, help="candidate actions per beam entry (K)")
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--suffix", default="", help="appended to the output file names, e.g. _depth3")
    parser.add_argument("--arc3", default="arc3")
    parser.add_argument("--make-tuning-set", metavar="PATH", default=None)
    args = parser.parse_args()
    if args.make_tuning_set:
        return make_tuning_set(args.make_tuning_set)

    device = get_device()
    run, _ = load_dsl(args.arc3)
    puzzle_set = torch.load(args.puzzle_file, weights_only=False)
    from src.dreamer.inference import load_trained
    model = load_trained(args.run_dir, device).model
    model.device = device
    freeze(model)
    machine = hardware(device)
    names = args.methods.split(",")
    reports = {name: {"hardware": machine, "arguments": vars(args)} for name in names}

    # One untimed expansion, so that CUDA start-up and kernel selection are not charged to the first puzzle.
    first = puzzle_set[int(args.depths.split(",")[0])][0]
    for name in names:
        Proposer(run, chooser(model, name, first["outputs"], args.count, torch.Generator().manual_seed(0)), device)(first["inputs"].unsqueeze(0))

    for depth in (int(d) for d in args.depths.split(",")):
        for name in names:
            results = []
            for index, puzzle in enumerate(puzzle_set[depth][:args.puzzles]):
                result = proposal_beam_search(puzzle, run, model, name, depth, args.beam, args.count, args.seed * 100000 + depth * 1000 + index)
                result.update({"hidden": puzzle["program"], "hidden_depth": depth, "shortest_found": puzzle.get("shortest_found")})
                results.append(result)
                print(f"{name} depth {depth} puzzle {index}: found {result['found_length']} solved {result['solved']} runs {result['runs']} "
                      f"passes {result['network_passes']} seconds {result['seconds']:.1f}", flush=True)
            solved = sum(r["solved"] for r in results) / len(results)
            print(f"{name} depth {depth}: solved {solved:.2f}  found lengths {sorted(r['found_length'] for r in results if r['found'])}  "
                  f"median runs {statistics.median(r['runs'] for r in results):.0f}  "
                  f"median passes {statistics.median(r['network_passes'] for r in results):.0f}  "
                  f"median seconds {statistics.median(r['seconds'] for r in results):.1f} "
                  f"(network {statistics.median(r['network_seconds'] for r in results):.1f}; {machine['gpu']}, {machine['cpu']})", flush=True)
            reports[name][f"{name}_depth{depth}"] = {"solved": solved, "per_puzzle": results}
            (pathlib.Path(args.run_dir) / f"{name}{args.suffix}.json").write_text(json.dumps(reports[name], indent=1))


if __name__ == "__main__":
    main()
