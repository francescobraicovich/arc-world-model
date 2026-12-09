"""The tree policy every arm of question B shares (arc3 docs/project/plan.md 7.5): batched best-first over programs.

A node is a program prefix; its state is the tuple of grids the prefix makes of the three example inputs; its value is
the cumulative reward v1 (arc3 `reward.py`, `step_outcome` per example) summed over the examples. Each iteration pops the
`batch` nodes of highest value (ties: shallower first, then first generated), and the arm's expander returns, for each,
the children it chose: distinct useful children only, so a child that leaves every example unchanged or makes any of
them one colour is dropped (a target is never one colour). Children are merged by state: a state reached again keeps the
path of higher value, on a tie the shorter, as long as it has not been expanded; an expanded state is closed. Nodes at
`depth_cap` are not expanded. The search stops at the first child whose grids are the three example outputs (`found`);
it is `solved` if that program also maps the test input to the test output.

The expansion order does not depend on the budget, so one run at the largest budget gives the whole cost curve: the
costs (seconds, interpreter runs, network passes, nodes expanded) are logged at the moment a program is found, and
success at budget X is the share of puzzles found within X.

Grids travel as bytes keys (`depth_suite.key_of`): the shape and cells of each example grid.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from src.dreamer.search import depth_suite as ds

DEPTH_CAP = 12
BATCH = 32


def decode(key: bytes) -> List[np.ndarray]:
    """The grids of a key made by `depth_suite.key_of`."""
    parts = key.split(b"|")
    out = []
    for shape, cells in zip(parts[0::2], parts[1::2]):
        rows, columns = np.frombuffer(shape, dtype=np.int8)
        out.append(np.frombuffer(cells, dtype=np.int8).reshape(int(rows), int(columns)))
    return out


def child_value(step_outcome, parent: Sequence[np.ndarray], child: Sequence[np.ndarray], outputs) -> float:
    """The reward of one step summed over the examples: reward v1 of (parent grid, child grid, output) per example."""
    return float(sum(step_outcome(p, c, o)[0] for p, c, o in zip(parent, child, outputs)))


def keep_child(parent: Sequence[np.ndarray], child) -> bool:
    """A child is useful when the DSL did not raise, some example changed, and no example became one colour."""
    if child is None:
        return False
    if all(ds.same(c, p) for c, p in zip(child, parent)):
        return False
    return not any(ds.one_colour(c) for c in child)


@dataclass
class Costs:
    seconds: float = 0.0
    interpreter_runs: int = 0          # one action on one grid
    network_passes: int = 0            # one network forward over one grid; a gradient step counts 3
    nodes_expanded: int = 0
    iterations: int = 0
    children: int = 0                  # distinct useful children returned by the expander, before merging

    def as_dict(self):
        return dict(self.__dict__)


class Record:
    """What the tree keeps per state: its best value, depth, parent state and action, and whether it was expanded."""
    __slots__ = ("value", "depth", "parent", "action", "expanded")

    def __init__(self, value, depth, parent, action, expanded=False):
        self.value, self.depth, self.parent, self.action, self.expanded = value, depth, parent, action, expanded


@dataclass
class Result:
    found: bool
    solved: bool
    program: Optional[List[int]]
    at_found: Optional[dict]           # costs when the program was found
    final: dict                        # costs when the search stopped
    stopped: str                       # "found", "budget", "exhausted"
    max_depth_expanded: int = 0
    frontier_left: int = 0
    states_seen: int = 0
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        return dict(self.__dict__)


def program_of(records: Dict[bytes, Record], key: bytes) -> List[int]:
    program = []
    while records[key].parent is not None:
        program.append(records[key].action)
        key = records[key].parent
    return program[::-1]


def best_first(puzzle: dict, expand: Callable, run_test: Callable, *, seconds: float, depth_cap: int = DEPTH_CAP,
               batch: int = BATCH, max_nodes: Optional[int] = None, costs: Optional[Costs] = None) -> Result:
    """Search one puzzle (arrays as in `depth_suite.as_arrays`).

    `expand(keys, costs)` takes the keys of up to `batch` nodes and returns, per node, a list of (action, child key,
    reward summed over the examples) for the distinct useful children the arm chose, adding what it spent to `costs`
    (interpreter runs, network passes). `run_test(program)` says whether the program maps the test input to the test
    output. The clock starts here: anything loaded before (a network, a worker pool) is not counted.
    """
    costs = costs or Costs()
    began = time.perf_counter()
    root = ds.key_of(puzzle["inputs"])
    target = ds.key_of(puzzle["outputs"])
    records = {root: Record(0.0, 0, None, None)}
    heap, counter = [(-0.0, 0, 0, root)], 1
    max_depth = 0
    stopped = "exhausted"
    while heap:
        if time.perf_counter() - began >= seconds or (max_nodes is not None and costs.nodes_expanded >= max_nodes):
            stopped = "budget"
            break
        popped = []
        while heap and len(popped) < batch:
            negative, depth, _, key = heapq.heappop(heap)
            record = records[key]
            if record.expanded or -negative != record.value or depth != record.depth or depth >= depth_cap:
                continue
            record.expanded = True
            popped.append(key)
        if not popped:
            continue
        lists = expand(popped, costs)
        costs.iterations += 1
        costs.nodes_expanded += len(popped)
        push, get = heapq.heappush, records.get
        for parent, children in zip(popped, lists):
            base = records[parent]
            max_depth = max(max_depth, base.depth)
            costs.children += len(children)
            base_value, depth = base.value, base.depth + 1
            for action, child, reward in children:
                value = base_value + reward
                if child == target:
                    records[child] = Record(value, depth, parent, int(action))
                    program = program_of(records, child)
                    costs.seconds = time.perf_counter() - began
                    at_found = costs.as_dict()
                    solved = bool(run_test(program))
                    return Result(True, solved, program, at_found, costs.as_dict(), "found", max_depth, len(heap),
                                  len(records))
                known = get(child)
                if known is not None:
                    # Keep the higher value, then the shorter path; an expanded state is closed.
                    if known.expanded or value < known.value or (value == known.value and depth >= known.depth):
                        continue
                    known.value, known.depth, known.parent, known.action = value, depth, parent, action
                else:
                    records[child] = Record(value, depth, parent, action)
                push(heap, (-value, depth, counter, child))
                counter += 1
    costs.seconds = time.perf_counter() - began
    return Result(False, False, None, None, costs.as_dict(), stopped, max_depth, len(heap), len(records))


# ───────────────────────────────────────────────────────────────────── #
# What a worker does with one node: shared by every arm
# ───────────────────────────────────────────────────────────────────── #
class NodeWorker:
    """Expands nodes of one puzzle in the interpreter. Lives in a worker process (or in the main one, for tests)."""

    def __init__(self, arc3=None):
        ds.arc3_path(arc3)
        from reward import step_outcome
        self.interp = ds.interpreter(arc3)
        self.step_outcome = step_outcome
        self.outputs = None

    def set_outputs(self, outputs: Sequence[np.ndarray]):
        self.outputs = [np.asarray(o, dtype=np.int8) for o in outputs]

    def children_all(self, key: bytes):
        """Every action (the environment arm): (children, interpreter runs)."""
        parent = decode(key)
        results = [self.interp.apply_all(g) for g in parent]
        # apply_all returns one shared array for every action with the same mask, so the checks and the rewards are
        # computed once per distinct result array (keyed by its id while `results` holds it) rather than per action.
        parent_bytes = [(g.shape, g.tobytes()) for g in parent]
        unchanged = [{} for _ in parent]
        rewards = [{} for _ in parent]
        one = {}
        out, seen_ids, seen = [], set(), set()
        for action in range(self.interp.num_actions):
            child = tuple(r[action] for r in results)
            if any(c is None for c in child):
                continue
            ids = tuple(id(c) for c in child)
            if ids in seen_ids:
                continue
            seen_ids.add(ids)
            same_as_parent = []
            for i, c in enumerate(child):
                flag = unchanged[i].get(ids[i])
                if flag is None:
                    flag = unchanged[i][ids[i]] = (c.shape, c.tobytes()) == parent_bytes[i]
                same_as_parent.append(flag)
            if all(same_as_parent):
                continue
            colours = []
            for i, c in enumerate(child):
                flag = one.get(ids[i])
                if flag is None:
                    flag = one[ids[i]] = ds.one_colour(c)
                colours.append(flag)
            if any(colours):
                continue
            child_key = ds.key_of(child)
            if child_key in seen:
                continue
            seen.add(child_key)
            parts = []
            for i, c in enumerate(child):
                reward = rewards[i].get(ids[i])
                if reward is None:
                    reward = rewards[i][ids[i]] = self.step_outcome(parent[i], c, self.outputs[i])[0]
                parts.append(reward)
            out.append((action, child_key, float(sum(parts))))      # the same summation as `child_value`
        return out, self.interp.num_actions * len(parent)

    def children_ordered(self, key: bytes, order: Sequence[int], count: int):
        """Actions in `order`, run until `count` distinct useful children are found or the order ends:
        (children, interpreter runs)."""
        parent = decode(key)
        out, seen, runs = [], set(), 0
        for action in order:
            action = int(action)
            triple = self.interp.decode_index(action)
            child = []
            for grid in parent:
                runs += 1
                result = self.interp.apply(grid, triple)
                if result is None:
                    break
                child.append(result)
            if len(child) < len(parent) or not keep_child(parent, child):
                continue
            child_key = ds.key_of(child)
            if child_key in seen:
                continue
            seen.add(child_key)
            out.append((action, child_key, child_value(self.step_outcome, parent, child, self.outputs)))
            if len(out) == count:
                break
        return out, runs

    def test_passes(self, program, test_input, test_output) -> bool:
        out = ds.run_program(self.interp, program, np.asarray(test_input, dtype=np.int8))
        return out is not None and ds.same(out, np.asarray(test_output, dtype=np.int8))


_worker: Dict[str, NodeWorker] = {}


def _init(arc3):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _worker["w"] = NodeWorker(arc3)
    _worker["outputs"] = None


def _with_outputs(outputs_key):
    """The worker, holding the outputs of the puzzle the job belongs to (every job carries them: a few hundred bytes)."""
    worker = _worker["w"]
    if _worker["outputs"] != outputs_key:
        worker.set_outputs(decode(outputs_key))
        _worker["outputs"] = outputs_key
    return worker


def _ping(_):
    """Wait a little, so that a map of these reaches every worker: the pool is warm when it returns."""
    time.sleep(0.2)
    return "w" in _worker


def _all(job):
    outputs_key, key = job
    return _with_outputs(outputs_key).children_all(key)


def _ordered(job):
    outputs_key, key, order, count = job
    return _with_outputs(outputs_key).children_ordered(key, order, count)


class Pool:
    """A persistent pool of `workers` processes, each holding the interpreter. With one worker, everything runs here."""

    def __init__(self, workers: int, arc3=None):
        import multiprocessing as mp
        self.workers = workers
        self.pool = mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(arc3,)) if workers > 1 else None
        self.local = NodeWorker(arc3) if workers <= 1 else None
        self.outputs_key = None
        if self.pool is not None:
            assert all(self.pool.map(_ping, range(2 * workers), chunksize=1))      # every worker has loaded the DSL

    def set_outputs(self, outputs):
        outputs = [np.asarray(o, dtype=np.int8) for o in outputs]
        self.outputs_key = ds.key_of(outputs)
        if self.local is not None:
            self.local.set_outputs(outputs)

    def map_all(self, keys):
        if self.local is not None:
            return [self.local.children_all(k) for k in keys]
        return self.pool.map(_all, [(self.outputs_key, k) for k in keys], chunksize=1)

    def map_ordered(self, jobs):
        if self.local is not None:
            return [self.local.children_ordered(*j) for j in jobs]
        return self.pool.map(_ordered, [(self.outputs_key, *j) for j in jobs], chunksize=1)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


def environment_expander(pool: Pool):
    """Arm A: every action of every popped node run in the interpreter, all CPU cores at once."""
    def expand(keys, costs):
        results = pool.map_all(keys)
        costs.interpreter_runs += sum(runs for _, runs in results)
        return [children for children, _ in results]
    return expand


def ordered_expander(pool: Pool, order_of: Callable, count: int):
    """Arms B, C and the floor: `order_of(keys, costs)` gives an ordering of the actions for each node (and adds the
    network passes it spent); the interpreter runs each node's ordering until `count` distinct useful children."""
    def expand(keys, costs):
        orders = order_of(keys, costs)
        results = pool.map_ordered([(k, np.asarray(o, dtype=np.int16), count) for k, o in zip(keys, orders)])
        costs.interpreter_runs += sum(runs for _, runs in results)
        return [children for children, _ in results]
    return expand


def node_seed(puzzle_seed: Sequence[int], key: bytes) -> List[int]:
    """A seed that depends on the puzzle and the node only, so an arm's random choices do not depend on the order of work."""
    import hashlib
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return [int(s) for s in puzzle_seed] + [int.from_bytes(digest[:4], "little"), int.from_bytes(digest[4:], "little")]


def random_order(puzzle_seed, num_actions: int):
    """The floor: a random ordering of all actions per node, seeded by the node."""
    def order_of(keys, costs):
        return [np.random.default_rng(node_seed(puzzle_seed, k)).permutation(num_actions) for k in keys]
    return order_of


def hardware():
    """The machine a search ran on: host, CPU model, cores, the slurm allocation and the GPU, if any."""
    import os
    import pathlib
    import platform
    import subprocess
    import sys
    info = {"host": platform.node(), "cores_visible": os.cpu_count(),
            "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        if sys.platform == "darwin":
            info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info
