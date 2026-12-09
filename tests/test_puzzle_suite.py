"""The puzzle-suite filters on hand-made cases, and determinism of the generator. `pytest tests/test_puzzle_suite.py` (CPU).

The filters run on a tiny made-up action set (six operations on 10 x 10 grids) swapped in for the DSL, so the
exhaustive two-action search finishes at once. The determinism tests use the real DSL and skip without ../arc3.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("DREAMER_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "puzzles"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import make_puzzle_suite  # noqa: E402
from src.dreamer.search import puzzles  # noqa: E402

ARC3 = REPO / "arc3"
needs_dsl = pytest.mark.skipif(not ARC3.exists(), reason=f"{ARC3} not found")

OPERATIONS = [np.fliplr, np.flipud, lambda g: (g + 1) % 5, lambda g: (g + 2) % 5, np.transpose, lambda g: g]


def fake_run(action, grid):
    return np.ascontiguousarray(OPERATIONS[int(action[0])](grid))


@pytest.fixture
def tiny_actions(monkeypatch):
    monkeypatch.setattr(puzzles, "NUM_ACTIONS", len(OPERATIONS))
    monkeypatch.setattr(puzzles, "ACTIONS", torch.tensor([(i, 0, 0) for i in range(len(OPERATIONS))]))


def puzzle_from(program, grids):
    """A puzzle whose first len(grids) - 1 grids are examples and whose last is the test input."""
    outputs = [puzzles.run_program(fake_run, program, g) for g in grids]
    return {"program": program, "inputs": torch.stack(grids[:-1]), "outputs": torch.stack(outputs[:-1]),
            "test_input": grids[-1], "test_output": outputs[-1]}


def random_grids(count, seed=0):
    rng = np.random.default_rng(seed)
    return [torch.from_numpy(rng.integers(0, 5, size=(10, 10))).long() for _ in range(count)]


def test_one_action_puzzle_is_found_at_length_one(tiny_actions):
    assert puzzles.shortest_within_two(puzzle_from([2], random_grids(4)), fake_run) == 1


def test_two_action_puzzle_is_length_two_and_invisible_to_max_len_one(tiny_actions):
    puzzle = puzzle_from([0, 2], random_grids(4))
    assert puzzles.shortest_within_two(puzzle, fake_run) == 2
    assert puzzles.shortest_within_two(puzzle, fake_run, max_len=1) == 0


def test_collapsing_program_is_caught(tiny_actions):
    """Adding 1, 2, 1 modulo 5 is adding 2 twice: three hidden actions, two needed."""
    assert puzzles.shortest_within_two(puzzle_from([2, 3, 2], random_grids(4)), fake_run) == 2


def test_three_action_puzzle_passes_the_filter(tiny_actions):
    """Flip, transpose, add 1 needs all three: no pair of the six operations composes to it."""
    assert puzzles.shortest_within_two(puzzle_from([0, 4, 2], random_grids(4)), fake_run) == 0


def test_two_first_actions_that_agree_on_one_example_are_both_tried(tiny_actions):
    """On a grid symmetric both ways, flipping left-right and up-down coincide; only up-down fits the other examples."""
    symmetric = random_grids(1, seed=9)[0]
    symmetric = torch.maximum(symmetric, symmetric.flip(0))
    symmetric = torch.maximum(symmetric, symmetric.flip(1))
    assert torch.equal(symmetric.flip(0), symmetric) and torch.equal(symmetric.flip(1), symmetric)
    puzzle = puzzle_from([1, 2], [symmetric, *random_grids(3)])
    assert puzzles.shortest_within_two(puzzle, fake_run) == 2


@needs_dsl
def test_fresh_grids_are_deterministic_and_follow_the_buffer_sampler():
    a, b = puzzles.fresh_grids(40, 7, str(ARC3)), puzzles.fresh_grids(40, 7, str(ARC3))
    assert torch.equal(a, b)
    assert not torch.equal(a, puzzles.fresh_grids(40, 8, str(ARC3)))
    assert a.shape == (40, 10, 10)
    for grid in a:
        rows, columns = int((grid[:, 0] >= 0).sum()), int((grid[0] >= 0).sum())
        assert 2 <= rows <= 10 and 2 <= columns <= 10
        assert (grid[:rows, :columns] >= 0).all() and (grid[rows:] == -1).all() and (grid[:, columns:] == -1).all()
        assert len(torch.unique(grid[grid >= 0])) <= puzzles.GRID_MAX_COLOURS


@needs_dsl
def test_candidates_are_deterministic_and_obey_the_filters(monkeypatch):
    monkeypatch.setattr(make_puzzle_suite, "ARC3", str(ARC3))
    run, _ = make_puzzle_suite.load_dsl(str(ARC3))
    for depth in (1, 2):
        for index in range(3):
            first = make_puzzle_suite.build_candidate(depth, index, run)
            second = make_puzzle_suite.build_candidate(depth, index, run)
            assert first[0] == second[0]
            if first[1] is None:
                continue
            assert all(torch.equal(first[1][key], second[1][key]) for key in ("inputs", "outputs", "test_input", "test_output"))
            assert first[1]["program"] == second[1]["program"] and len(first[1]["program"]) == depth
            if depth == 2:
                assert puzzles.shortest_within_two(first[1], run, max_len=1) == 0
    assert make_puzzle_suite.build_candidate(1, 0, run)[1]["program"] != make_puzzle_suite.build_candidate(1, 1, run)[1]["program"]


def test_shortest_found_is_the_minimum_over_baselines():
    suite = {1: [{}, {}, {}], "candidates_tried": {1: 3}}

    def report(name, lengths):
        return {f"{name}_depth1": {"per_puzzle": [{"found_length": n} for n in lengths]}}

    reports = {"best": report("best", [3, None, None]), "exact_beam": report("exact_beam", [4, 5, None])}
    make_puzzle_suite.fill_shortest_found(suite, reports)
    assert [p["shortest_found"] for p in suite[1]] == [3, 5, None]
