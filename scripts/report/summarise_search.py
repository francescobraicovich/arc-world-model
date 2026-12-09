#!/usr/bin/env python3
"""Every table about searching with the world model, from the run directories and nothing else.

    python scripts/report/summarise_search.py        # -> results/search/summary.json, RESULTS.md

Reads: eval.json (simulation quality), smoothness.json (mixture test), relax_{soft,latent}.json
(one-step gradient search) for the four networks, and puzzles.json / puzzles_baselines.json
(multi-step search). A missing file leaves its cell empty rather than failing.
"""
import json
import pathlib
import statistics

NETS = {"post1/chain_seed0": "chain", "post2/chain_vae_seed0": "chain, VAE latent",
        "post1/flat_seed0": "flat", "post2/flat_vae_seed0": "flat, VAE latent"}
SEED1 = {"post1/chain_seed1": "chain", "post2/chain_vae_seed1": "chain, VAE latent",
         "post1/flat_seed1": "flat", "post2/flat_vae_seed1": "flat, VAE latent"}
PUZZLE_FILES = ("beam", "latent_beam")
OUT = pathlib.Path("results/search")


def read(path):
    path = pathlib.Path("runs") / path
    return json.loads(path.read_text()) if path.exists() else None


def pct(x, digits=0):
    return "–" if x is None else f"{100 * x:.{digits}f}%"


BEAM, KEPT, K = 8, 8, 3  # beam width, and the number of example pairs per puzzle


def simulated(method, result, depth):
    """Grids a network evaluated: recorded by newer runs, derived for the first network-beam runs.

    The network beam expands every action of every kept program, so its count is fixed by how many
    depths it went through before it stopped (the hidden depth when it fails, the program's length
    when it succeeds): the first depth has one program, every later one has BEAM of them.
    """
    if "simulated" in result:
        return result["simulated"]
    if method != "beam":
        return 0
    reached = result["found_length"] if result["found"] and result.get("found_length") else depth
    return K * 2484 * (1 + BEAM * (reached - 1))


def valid_puzzles():
    """Per hidden depth, the puzzle indices that count: no program shorter than the audit allows.

    Depth 1 keeps all; depth 2 keeps those no single action solves; depth 3 and up keep those no
    program of two actions or fewer solves (results/search/puzzle_audit.json, exact audit).
    """
    audit = json.loads(pathlib.Path("results/search/puzzle_audit.json").read_text()) \
        if pathlib.Path("results/search/puzzle_audit.json").exists() else None
    if audit is None:
        return None
    want = lambda depth, shortest: depth == 1 or shortest == (2 if depth == 2 else 0)
    return {int(d): {i for i, v in enumerate(vals) if want(int(d), v)} for d, vals in audit.items()}


def puzzle_rows(report, valid=None):
    rows = {}
    for key, value in (report or {}).items():
        method, depth = key.rsplit("_depth", 1)
        keep = None if valid is None else valid.get(int(depth), set())
        results = [r for i, r in enumerate(value["per_puzzle"]) if keep is None or i in keep]
        if not results:
            continue
        rows.setdefault(method, {})[int(depth)] = {
            "n": len(results), "solved": sum(r["solved"] for r in results) / len(results),
            "solved_each": [bool(r["solved"]) for r in results],
            "median_runs": statistics.median(r["runs"] for r in results),
            "median_simulated": statistics.median(simulated(method, r, int(depth)) for r in results),
            "mean_seconds": statistics.fmean(r["seconds"] for r in results),
            "shorter_than_hidden": sum(1 for r in results if r["found"] and r.get("found_length")
                                       and r["found_length"] < len(r["hidden"]))}
    return rows


def paired_comparisons(summary, low=3, high=6, draws=10000):
    """Solve-rate difference between two methods on the same puzzles, depths low..high pooled.

    Every method sees the identical puzzles, so the comparison is paired: a paired bootstrap over
    puzzles gives the interval, and `only_a` / `only_b` count the puzzles solved by one method alone.
    """
    import random

    def pooled(method_rows):
        out = []
        for depth in range(low, high + 1):
            row = method_rows.get(depth)
            if row is None:
                return None
            out += row["solved_each"]
        return out

    def find(name, method):
        source = summary["puzzles"].get(name, {})
        return pooled(source.get(method, {}))

    pairs = {
        "chain latent beam vs all 2,484 exact": (("chain", "latent_beam"), ("controls", "exact_beam")),
        "chain latent beam vs 64 random": (("chain", "latent_beam"), ("controls", "random_beam")),
        "chain latent beam vs best-first": (("chain", "latent_beam"), ("controls", "best")),
        "chain network beam vs all 2,484 exact": (("chain", "beam"), ("controls", "exact_beam")),
        "chain network beam vs best-first": (("chain", "beam"), ("controls", "best")),
        "chain VAE latent beam vs chain latent beam": (("chain, VAE latent", "latent_beam"), ("chain", "latent_beam")),
        "flat latent beam vs chain latent beam": (("flat", "latent_beam"), ("chain", "latent_beam")),
    }
    rng = random.Random(0)
    out = {}
    for label, (a, b) in pairs.items():
        xs, ys = find(*a), find(*b)
        if xs is None or ys is None or len(xs) != len(ys):
            continue
        n = len(xs)
        diffs = []
        for _ in range(draws):
            idx = [rng.randrange(n) for _ in range(n)]
            diffs.append(sum(xs[i] - ys[i] for i in idx) / n)
        diffs.sort()
        out[label] = {"n": n, "a": sum(xs) / n, "b": sum(ys) / n, "difference": (sum(xs) - sum(ys)) / n,
                      "ci95": [diffs[int(0.025 * draws)], diffs[int(0.975 * draws)]],
                      "only_a": sum(1 for x, y in zip(xs, ys) if x and not y),
                      "only_b": sum(1 for x, y in zip(xs, ys) if y and not x)}
    return out


def main():
    valid = valid_puzzles()
    summary = {"simulation": {}, "mixture": {}, "relax": {}, "puzzles": {}}
    for path, name in NETS.items():
        evaluation = read(f"{path}/eval.json")
        if evaluation:
            summary["simulation"][name] = {s: evaluation["one_step"][s]["exact_match"] for s in ("val", "val_comp")}
        summary["mixture"][name] = read(f"{path}/smoothness.json")
        summary["relax"][name] = {m: (read(f"{path}/relax_{m}.json") or {}).get("summary") for m in ("soft", "latent")}
        summary["puzzles"][name] = {}
        for kind in PUZZLE_FILES:
            summary["puzzles"][name].update(puzzle_rows(read(f"{path}/puzzles_{kind}.json"), valid))
    summary["puzzles_seed1"] = {}
    for path, name in SEED1.items():
        summary["puzzles_seed1"][name] = {}
        for kind in PUZZLE_FILES:
            summary["puzzles_seed1"][name].update(puzzle_rows(read(f"{path}/puzzles_{kind}.json"), valid))
    controls = {}
    for report in (read("post2/puzzles_baselines.json"), read("post2/puzzles_exact_beam_12345.json"),
                   read("post2/puzzles_exact_beam_678.json"), read("post2/puzzles_random_beam.json")):
        for method, rows in puzzle_rows(report, valid).items():
            controls.setdefault(method, {}).update(rows)
    summary["puzzles"]["controls"] = controls
    summary["paired"] = paired_comparisons(summary)
    summary["audited"] = valid is not None
    summary["valid_counts"] = None if valid is None else {d: len(v) for d, v in sorted(valid.items())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    lines = ["# Search results", "", "Generated by `scripts/report/summarise_search.py` from `runs/`.", "",
             "## Simulation quality (exact next grid, seed 0)", "",
             "| network | unseen episodes | held-out triples |", "|---|---|---|"]
    for name, row in summary["simulation"].items():
        lines.append(f"| {name} | {pct(row['val'], 1)} | {pct(row['val_comp'], 1)} |")
    lines += ["", "## One-step relax-and-round (100 tasks)", "",
              "| network | mode | best restart fits | local search fits | best restart is the true action |",
              "|---|---|---|---|---|"]
    for name, modes in summary["relax"].items():
        for mode, s in modes.items():
            if s:
                lines.append(f"| {name} | {mode} | {pct(s['best_restart_fits'])} | {pct(s['local_search_fits'])} | {pct(s['best_restart_is_true'])} |")
    lines += ["", "## Mixture test: KL of the network to the blended outcome, nats per cell", "",
              "| network | factor | 25% | 50% | 75% |", "|---|---|---|---|---|"]
    for name, report in summary["mixture"].items():
        for factor, row in (report or {}).items():
            lines.append(f"| {name} | {factor} | " + " | ".join(f"{row[l]['kl']:.2f}" for l in ("0.25", "0.5", "0.75")) + " |")
    lines += ["", "## Puzzles: share solved / median interpreter runs / mean seconds", "",
              ("Only puzzles the exact audit confirms have no shorter program (counts per depth: "
               + ", ".join(f"{d}: {n}" for d, n in summary["valid_counts"].items()) + ").") if summary["valid_counts"] else "Unaudited: every puzzle counted.", ""]
    for name, methods in summary["puzzles"].items():
        for method, depths in methods.items():
            lines += [f"### {name}: {method}", "",
                      "| depth | solved | median interpreter runs | median grids simulated | seconds |", "|---|---|---|---|---|"]
            for depth, r in sorted(depths.items()):
                lines.append(f"| {depth} | {pct(r['solved'])} | {r['median_runs']:.0f} | {r['median_simulated']:.0f} | {r['mean_seconds']:.1f} |")
            lines.append("")
    if summary["paired"]:
        lines += ["## Paired comparisons, depths 3 to 6 pooled", "",
                  "| comparison | n | A | B | A - B (95% CI) | solved only by A | only by B |", "|---|---|---|---|---|---|---|"]
        for label, r in summary["paired"].items():
            lines.append(f"| {label} | {r['n']} | {pct(r['a'])} | {pct(r['b'])} | {100 * r['difference']:+.0f} points "
                         f"({100 * r['ci95'][0]:+.0f} to {100 * r['ci95'][1]:+.0f}) | {r['only_a']} | {r['only_b']} |")
        lines.append("")
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    print(f"wrote {OUT}/summary.json and RESULTS.md")


if __name__ == "__main__":
    main()
