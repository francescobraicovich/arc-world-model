"""Tests for src/dreamer/search/shortcuts.py: shortcuts are real, reduced programs reproduce the examples."""
import json
import pathlib

import numpy as np
import pytest

from src.dreamer.search import depth_suite as ds
from src.dreamer.search import shortcuts

SUITE = pathlib.Path(__file__).resolve().parents[1] / "data" / "depth_suite_val.json"


@pytest.fixture(scope="module")
def interp():
    return ds.interpreter()


def _replays(interp, puzzle, program):
    return all(ds.same(ds.run_program(interp, program, np.asarray(g, np.int8)), np.asarray(o, np.int8))
               for g, o in zip(puzzle["inputs"], puzzle["outputs"]))


def _two_step_with_one_step_equivalent(interp, starts):
    """A program [a, b] whose end state one action c also reaches (so it must reduce to length 1)."""
    s0 = [np.asarray(g, np.int8) for g in starts]
    one_step = {}
    for c in range(interp.num_actions):
        out = [interp.apply(g, interp.decode_index(c)) for g in s0]
        if all(o is not None for o in out) and not any(ds.one_colour(o) for o in out):
            one_step.setdefault(ds.key_of(out), c)
    for a in range(interp.num_actions):
        s1 = [interp.apply(g, interp.decode_index(a)) for g in s0]
        if any(o is None or ds.one_colour(o) for o in s1) or ds.key_of(s1) == ds.key_of(s0):
            continue
        for b in range(interp.num_actions):
            s2 = [interp.apply(g, interp.decode_index(b)) for g in s1]
            if any(o is None for o in s2):
                continue
            key = ds.key_of(s2)
            if key in one_step and key not in (ds.key_of(s0), ds.key_of(s1)):
                return [a, b], s2
    return None, None


def test_a_composable_pair_reduces_to_one_action(interp):
    rng = np.random.default_rng(0)
    starts = [rng.integers(0, 4, size=(5, 5)).astype(np.int8) for _ in range(3)]
    program, outputs = _two_step_with_one_step_equivalent(interp, starts)
    assert program is not None
    puzzle = {"inputs": [g.tolist() for g in starts], "outputs": [g.tolist() for g in outputs], "program": program}
    reduced, found = shortcuts.reduce_program(interp, puzzle)
    assert len(reduced) == 1
    assert _replays(interp, puzzle, reduced)
    assert found[0][2] == reduced


@pytest.mark.skipif(not SUITE.exists(), reason="the calibration suite is not built")
@pytest.mark.parametrize("pid", ["val-random-d4-00", "val-arc_train-d12-00", "val-rearc-d8-03"])
def test_suite_programs_reduce_within_the_certified_bounds(interp, pid):
    puzzle = next(p for p in json.loads(SUITE.read_text())["puzzles"] if p["id"] == pid)
    reduced, found = shortcuts.reduce_program(interp, puzzle)
    assert 4 <= len(reduced) <= puzzle["depth"]       # certified: no program of 3 or fewer
    assert _replays(interp, puzzle, reduced)
    states = shortcuts.hidden_states(interp, puzzle)
    for i, targets in found.items():                   # every shortcut really maps s_i to s_j
        for j, actions in targets.items():
            grids = states[i]
            for action in actions:
                grids = [interp.apply(g, interp.decode_index(action)) for g in grids]
            assert ds.key_of(grids) == ds.key_of(states[j]) and len(actions) < j - i
