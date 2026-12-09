"""
Trajectories from one start grid to one target, and the depth fields that describe the pair.

A *group* is a start grid, a target, one successful program and a few unsuccessful trajectories towards the same target.
Everything here is a function of the DSL (`Interpreter`) and a random generator; nothing reads the environment or a reward
(docs/PLAN.md, 7.1). Rewards are computed from the stored grids when the data is loaded.

* success: k actions drawn at random, each changing the grid and none leaving a single colour; the target is the last grid.
  Rejected if the target is already reached before step k (the environment would stop there) or equals the start.
* walk from the start, branch from state j: random actions towards the same target, the first one with an outcome other than
  the success path's, at most k - j of them, ending when the grid becomes one colour (the environment truncates there) and
  discarded and redrawn if the target is reached. No-ops are allowed. A branch's rows start at state j: the success prefix is
  not repeated.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from buffer.interpreter import Action, Interpreter, is_one_colour, same_grid


@dataclass
class Step:
    action: Action
    colour: int
    mask: np.ndarray            # boolean, shape of the state
    state: np.ndarray
    next_state: np.ndarray


@dataclass
class Trajectory:
    kind: str                   # "success" | "branch" | "walk"
    branch_step: int            # index of the success state it starts from (0 for a walk, -1 for the success itself)
    steps: List[Step]


@dataclass
class Group:
    start: np.ndarray
    target: np.ndarray
    success: Trajectory
    negatives: List[Trajectory]
    pruned_depth: int
    within_two: int                                   # 1 yes, 0 no, -1 not computed
    cycles: int = 0

    @property
    def depth(self) -> int:
        return len(self.success.steps)


def sample_depth(spec: dict, rng: np.random.Generator) -> int:
    """Depth of the success program from a distribution spec: {"type": "fixed"|"uniform"|"poisson", ...}."""
    kind = spec["type"]
    if kind == "fixed":
        return int(spec["depth"])
    if kind == "uniform":
        return int(rng.integers(spec["minimum"], spec["maximum"] + 1))
    if kind == "poisson":
        return int(np.clip(rng.poisson(spec["lambda"]), spec["minimum"], spec["maximum"]))
    raise ValueError(f"unknown depth distribution {kind!r}")


def _step(interp: Interpreter, state: np.ndarray, action: Action, counters: Counter) -> Optional[Step]:
    out = interp.run(state, action)
    if out is None:
        counters["dsl_exception"] += 1
        return None
    colour, mask, next_state = out
    return Step(action, colour, mask, state, next_state)


def sample_success(interp: Interpreter, start: np.ndarray, depth: int, rng: np.random.Generator,
                   counters: Counter) -> Optional[Trajectory]:
    """A program of `depth` actions that each change the grid and never leave one colour; None if a step finds no such action."""
    steps: List[Step] = []
    state = start
    for _ in range(depth):
        for index in rng.permutation(interp.num_actions):
            step = _step(interp, state, interp.decode_index(int(index)), counters)
            if step is None:
                continue
            if same_grid(step.next_state, state):
                continue
            if is_one_colour(step.next_state):
                counters["success_one_colour_rejected"] += 1
                continue
            break
        else:
            counters["success_no_valid_action"] += 1
            return None
        steps.append(step)
        state = step.next_state
    target = steps[-1].next_state
    if same_grid(target, start):
        counters["success_returns_to_start"] += 1
        return None
    if any(same_grid(s.next_state, target) for s in steps[:-1]):
        counters["success_reaches_target_early"] += 1
        return None
    return Trajectory("success", -1, steps)


def sample_negative(interp: Interpreter, success: Trajectory, branch: int, rng: np.random.Generator,
                    counters: Counter, retries: int = 20, tries_per_step: int = 200) -> Optional[Trajectory]:
    """An unsuccessful trajectory towards the success path's target, leaving the success path at state `branch`."""
    steps = success.steps
    target = steps[-1].next_state
    origin = steps[branch].state
    contrast = steps[branch].next_state                 # the first action's outcome must differ from this
    horizon = len(steps) - branch
    for _ in range(retries):
        state, taken, tried, abandoned = origin, [], set(), False
        for position in range(horizon):
            step = None
            for _ in range(tries_per_step):
                index = int(rng.integers(interp.num_actions))
                if index in tried:
                    continue
                tried.add(index)
                step = _step(interp, state, interp.decode_index(index), counters)
                if step is None:
                    continue
                if position == 0 and same_grid(step.next_state, contrast):
                    step = None
                    continue
                break
            if step is None:
                counters["negative_no_action"] += 1
                abandoned = True
                break
            if same_grid(step.next_state, target):
                counters["negative_reached_target"] += 1
                abandoned = True                        # discarded and redrawn
                break
            taken.append(step)
            if is_one_colour(step.next_state):
                break                                   # the environment truncates here
            if not same_grid(step.next_state, state):
                state, tried = step.next_state, set()
        if not abandoned and taken:
            return Trajectory("branch" if branch > 0 else "walk", branch, taken)
    counters["negative_gave_up"] += 1
    return None


def prune(interp: Interpreter, start: np.ndarray, program: Sequence[Action], target: np.ndarray) -> List[Action]:
    """Greedily delete actions whose removal leaves the final grid unchanged, until none can go (an upper bound on the shortest program)."""
    program = list(program)
    progress = True
    while progress:
        progress = False
        for index in range(len(program)):
            trial = program[:index] + program[index + 1:]
            result = interp.run_program(start, trial)
            if result is not None and same_grid(result, target):
                program, progress = trial, True
                break
    return program


def shortest_within_two(interp: Interpreter, start: np.ndarray, target: np.ndarray) -> int:
    """1 or 2 if a program of that many actions maps start to target, else 0. Exhaustive: every action, then every action
    after every distinct grid the first one gives (about 115 x 2,070 runs when the answer is no)."""
    children = {}
    for index in range(interp.num_actions):
        out = interp.apply(start, interp.decode_index(index))
        if out is None:
            continue
        if same_grid(out, target):
            return 1
        if not same_grid(out, start):
            children.setdefault(out.tobytes(), out)
    for child in children.values():
        for index in range(interp.num_actions):
            out = interp.apply(child, interp.decode_index(index))
            if out is not None and same_grid(out, target):
                return 2
    return 0


def make_group(interp: Interpreter, start: np.ndarray, rng: np.random.Generator, counters: Counter, *,
               depth_spec: dict, negatives: Sequence[int] = (2, 3), walk_probability: float = 0.5) -> Optional[Group]:
    """One group from `start`, or None if no valid success program was found or its target is degenerate.

    `within_two` is 1 when the pruned program has at most two actions (that program is the proof) and otherwise -1, not
    computed: the exact check costs about 15 s a pair (`shortest_within_two`), so the caller runs it on a chosen subset.
    """
    depth = sample_depth(depth_spec, rng)
    success = sample_success(interp, start, depth, rng, counters)
    if success is None:
        return None
    target = success.steps[-1].next_state
    states = [start] + [s.next_state for s in success.steps]
    cycles = sum(same_grid(a, b) for i, a in enumerate(states) for b in states[i + 1:-1])

    wanted = int(rng.choice(list(negatives)))
    trajectories = []
    for _ in range(wanted):
        if depth > 1 and rng.random() >= walk_probability:
            branch = int(rng.integers(1, depth))
        else:
            branch = 0
        trajectory = sample_negative(interp, success, branch, rng, counters)
        if trajectory is not None:
            trajectories.append(trajectory)
    if not trajectories:
        counters["group_without_negatives"] += 1
        return None

    program = [s.action for s in success.steps]
    pruned = len(prune(interp, start, program, target))
    within_two = 1 if pruned <= 2 else -1
    return Group(start, target, success, trajectories, pruned, within_two, cycles)
