"""The search puzzles of arc3 docs/project/plan.md 7.1 and 7.5, stratified by depth.

A puzzle is four start grids from one source, a hidden program of `depth` actions of the language, and the four grids the
program makes of them: three example pairs the search sees and one test pair it does not. The search is solved when its
program reproduces the three example outputs and the test output.

* Sources (the evaluation sets of data v2): `random` (fresh grids from the training sampler, a seed per split), `rearc`
  (four draws of one held-out re-ARC generator), `arc_train` (grids of one real ARC-1 training task whose generator is held
  out), `arc_eval` (grids of one ARC-1 evaluation task; test only). The calibration suite uses the validation sources, the
  reported suite the test sources.
* The hidden program is drawn step by step, each action uniform among those that change all four grids, leave none of
  them a single colour, and do not return the four grids to a state they were in before.
* Filters, all on the three example pairs (what the search sees):
    necessity      deleting any one step stops the program reproducing the examples, so the greedy pruning of data v2
                   (`pruned_depth`) leaves all `depth` steps;
    shortest > 3   no program of three or fewer actions reproduces the examples (`shortest_program`, exhaustive over the
                   joint states of the three examples). This implies data v2's `within_two` false, and certifies that the
                   true distance is at least 4. `depth` is an upper bound on it.

Grids are unpadded int8 numpy arrays throughout; the interpreter is arc3's (`buffer/interpreter.py`).
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ARC3 = pathlib.Path(__file__).resolve().parents[3] / "arc3"
EXAMPLES = 3                    # example pairs the search sees; one more pair is the test
SETS = ("random", "rearc", "arc_train", "arc_eval")
SOURCES = {"val": ("random", "rearc", "arc_train"), "test": ("random", "rearc", "arc_train", "arc_eval")}
SPLIT_CODE = {"val": 1, "test": 2}
CERTIFIED_SHORTEST = 3          # no program of this many actions or fewer reproduces the examples
CANVAS = 10


def arc3_path(arc3=None) -> pathlib.Path:
    path = pathlib.Path(arc3 or ARC3).resolve()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def interpreter(arc3=None):
    arc3_path(arc3)
    from buffer.interpreter import Interpreter
    return Interpreter("default")


def key_of(grids: Sequence[np.ndarray]) -> bytes:
    """One key for a tuple of grids, shapes included."""
    parts = []
    for grid in grids:
        parts.append(np.asarray(grid.shape, dtype=np.int8).tobytes())
        parts.append(np.ascontiguousarray(grid, dtype=np.int8).tobytes())
    return b"|".join(parts)


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b))


def one_colour(grid: np.ndarray) -> bool:
    return grid.size > 0 and bool(grid.min() == grid.max())


# ───────────────────────────────────────────────────────────────────── #
# Start grids
# ───────────────────────────────────────────────────────────────────── #
class Sources:
    """Four distinct start grids for a puzzle, from one source and split. Every draw is a function of its seed."""

    def __init__(self, split: str, arc_dir: str, arc3=None):
        arc3_path(arc3)
        from buffer import data_v2
        assert split in SOURCES
        self.split, self.data_v2 = split, data_v2
        self.cfg = data_v2.load_config()
        self.rearc_tasks = data_v2.load_rearc_tasks(self.cfg)["tasks"][split]
        held_out = set(self.rearc_tasks)
        enough = lambda table: {t: g for t, g in table.items() if len(g) >= EXAMPLES + 1}  # noqa: E731
        self.real = {"arc_train": enough(data_v2.load_real_grids(pathlib.Path(arc_dir), "training", CANVAS, held_out))}
        if split == "test":
            self.real["arc_eval"] = enough(data_v2.load_real_grids(pathlib.Path(arc_dir), "evaluation", CANVAS))

    def tasks(self, source: str) -> List[str]:
        if source == "rearc":
            return list(self.rearc_tasks)
        if source in self.real:
            return sorted(self.real[source])
        return []

    def draw(self, source: str, seed: Sequence[int]) -> Tuple[List[np.ndarray], Optional[str]]:
        """(four distinct grids of at least two colours, task id or None)."""
        rng = np.random.default_rng(list(seed))
        if source == "random":
            spec, grids, keys = self.cfg["random_grids"], [], set()
            from buffer.generation_core import sample_random_grid
            while len(grids) < EXAMPLES + 1:
                grid = np.asarray(sample_random_grid(rng, spec["h_lambda"], spec["w_lambda"], spec["max_colours"],
                                                     max_size=CANVAS), dtype=np.int8)
                if not one_colour(grid) and key_of([grid]) not in keys:
                    keys.add(key_of([grid]))
                    grids.append(grid)
            return grids, None
        if source == "rearc":
            from rearc.sample import DrawFailed, call_ceiling, draw_pair
            low, high = self.cfg["rearc"]["ceiling_range"]
            for _ in range(20):
                task = self.rearc_tasks[int(rng.integers(len(self.rearc_tasks)))]
                grids, keys = [], set()
                for call in range(40):
                    key = f"suite:{self.split}:{'-'.join(str(s) for s in seed)}:{task}:{call}"
                    try:
                        pair = draw_pair(task, key, 0.0, call_ceiling(key, low, high), self.cfg["rearc"].get("timeout", 5.0))
                    except DrawFailed:
                        continue
                    for grid in pair:
                        grid = np.asarray(grid, dtype=np.int8)
                        if max(grid.shape) <= CANVAS and not one_colour(grid) and key_of([grid]) not in keys:
                            keys.add(key_of([grid]))
                            grids.append(grid)
                    if len(grids) >= EXAMPLES + 1:
                        order = rng.permutation(len(grids))[:EXAMPLES + 1]
                        return [grids[i] for i in order], task
            raise RuntimeError(f"no re-ARC task gave four grids for seed {seed}")
        table = self.real[source]
        task = sorted(table)[int(rng.integers(len(table)))]
        order = rng.permutation(len(table[task]))[:EXAMPLES + 1]
        return [np.asarray(table[task][i], dtype=np.int8) for i in order], task


# ───────────────────────────────────────────────────────────────────── #
# Hidden programs and the filters
# ───────────────────────────────────────────────────────────────────── #
def joint_children(interp, grids: Sequence[np.ndarray]):
    """For every action, the tuple of its results on `grids` (None if it raises on any of them)."""
    results = [interp.apply_all(g) for g in grids]
    out = []
    for action in range(interp.num_actions):
        child = tuple(r[action] for r in results)
        out.append(None if any(c is None for c in child) else child)
    return out


def draw_program(interp, starts: Sequence[np.ndarray], depth: int, rng: np.random.Generator):
    """(program, the grids after each step) or None. Each step is uniform among the actions that change every grid,
    leave none of them one colour and do not return the grids to an earlier joint state."""
    grids, program, states = list(starts), [], [list(starts)]
    history = {key_of(starts)}
    for _ in range(depth):
        valid = []
        for action, child in enumerate(joint_children(interp, grids)):
            if child is None or any(same(c, g) for c, g in zip(child, grids)) or any(one_colour(c) for c in child):
                continue
            if key_of(child) in history:
                continue
            valid.append((action, child))
        if not valid:
            return None
        action, child = valid[int(rng.integers(len(valid)))]
        history.add(key_of(child))
        grids, program = list(child), program + [action]
        states.append(grids)
    return program, states


def run_program(interp, program: Sequence[int], grid: np.ndarray) -> Optional[np.ndarray]:
    for action in program:
        grid = interp.apply(grid, interp.decode_index(int(action)))
        if grid is None:
            return None
    return grid


def reproduces(interp, program, inputs, outputs) -> bool:
    for grid, want in zip(inputs, outputs):
        out = run_program(interp, program, grid)
        if out is None or not same(out, want):
            return False
    return True


def pruned_length(interp, program, inputs, outputs) -> int:
    """data v2's `pruned_depth` on several pairs at once: greedily delete steps whose removal keeps every output."""
    program = list(program)
    progress = True
    while progress:
        progress = False
        for index in range(len(program)):
            trial = program[:index] + program[index + 1:]
            if reproduces(interp, trial, inputs, outputs):
                program, progress = trial, True
                break
    return len(program)


def shortest_program(interp, inputs, outputs, max_length: int = CERTIFIED_SHORTEST):
    """(length of the shortest program of at most `max_length` actions that maps every input to its output, or 0;
    distinct joint states first reached at each depth below `max_length`).

    Exhaustive and exact: breadth-first over the joint states of all the pairs, each state expanded once. One-colour
    states are kept (a program may pass through one) and joint no-ops cannot make a new state. At the last depth the
    joint states are grouped by their first grid, which is expanded once per group; the other grids of a group's states
    are run only for the actions that already map the first grid to its output.
    """
    target = key_of(outputs)
    seen = {key_of(inputs)}
    frontier, counts = [list(inputs)], []
    for depth in range(1, max_length + 1):
        if depth == max_length:
            groups: Dict[bytes, List[list]] = {}
            for state in frontier:
                groups.setdefault(key_of(state[:1]), []).append(state)
            for states in groups.values():
                for action, out in enumerate(interp.apply_all(states[0][0])):
                    if out is None or not same(out, outputs[0]):
                        continue
                    triple = interp.decode_index(action)
                    for state in states:
                        rest = [interp.apply(g, triple) for g in state[1:]]
                        if all(r is not None and same(r, w) for r, w in zip(rest, outputs[1:])):
                            return depth, counts
            return 0, counts
        nxt = []
        for state in frontier:
            for child in joint_children(interp, state):
                if child is None:
                    continue
                key = key_of(child)
                if key == target:
                    return depth, counts
                if key not in seen:
                    seen.add(key)
                    nxt.append(list(child))
        counts.append(len(nxt))
        frontier = nxt
    return 0, counts


def useful_children(interp, grids: Sequence[np.ndarray]) -> Dict[str, int]:
    """What one expansion of a search node gives: actions that raise, change nothing, make any grid one colour, and the
    distinct useful children (joint states with no grid one colour, other than the node itself)."""
    counts = {"raises": 0, "no_op": 0, "one_colour": 0, "useful_actions": 0}
    distinct = set()
    for child in joint_children(interp, grids):
        if child is None:
            counts["raises"] += 1
        elif all(same(c, g) for c, g in zip(child, grids)):
            counts["no_op"] += 1
        elif any(one_colour(c) for c in child):
            counts["one_colour"] += 1
        else:
            counts["useful_actions"] += 1
            distinct.add(key_of(child))
    counts["distinct_useful"] = len(distinct)
    return counts


def candidate(interp, sources: Sources, source: str, depth: int, seed: Sequence[int], certify: bool = True):
    """(status, puzzle or None). status: 'unbuilt', 'necessity', 'shortest', or 'accepted'."""
    starts, task = sources.draw(source, list(seed) + [0])
    drawn = draw_program(interp, starts, depth, np.random.default_rng(list(seed) + [1]))
    if drawn is None:
        return "unbuilt", None
    program, states = drawn
    inputs, outputs = starts[:EXAMPLES], states[-1][:EXAMPLES]
    if pruned_length(interp, program, inputs, outputs) != depth:
        return "necessity", None
    puzzle = {"source": source, "split": sources.split, "task": task, "depth": depth, "seed": list(seed),
              "program": [int(a) for a in program],
              "inputs": [g.tolist() for g in inputs], "outputs": [g.tolist() for g in outputs],
              "test_input": starts[EXAMPLES].tolist(), "test_output": states[-1][EXAMPLES].tolist(),
              "path_useful_children": [useful_children(interp, s[:EXAMPLES])["distinct_useful"] for s in states[:-1]]}
    if certify:
        shortest, counts = shortest_program(interp, inputs, outputs)
        if shortest:
            return "shortest", {**puzzle, "shortest": shortest}
        puzzle["joint_states_by_depth"] = counts
        puzzle["shortest_at_least"] = CERTIFIED_SHORTEST + 1
    return "accepted", puzzle


def as_arrays(puzzle: dict) -> dict:
    """The grids of a stored puzzle as int8 arrays."""
    grid = lambda g: np.asarray(g, dtype=np.int8)  # noqa: E731
    return {**puzzle, "inputs": [grid(g) for g in puzzle["inputs"]], "outputs": [grid(g) for g in puzzle["outputs"]],
            "test_input": grid(puzzle["test_input"]), "test_output": grid(puzzle["test_output"])}


def load_suite(path) -> List[dict]:
    return [as_arrays(p) for p in json.loads(pathlib.Path(path).read_text())["puzzles"]]
