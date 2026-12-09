"""The irreducible puzzle suite's filters on hand-made cases, and determinism of its generator. CPU, a few seconds.

The filters run on a tiny made-up action set swapped in for the DSL (as in test_puzzle_suite.py); the generator tests
use the real DSL and skip without ../arc3.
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

import make_puzzle_suite_irreducible as suite  # noqa: E402
from src.dreamer.search import puzzles  # noqa: E402

ARC3 = REPO / "arc3"
needs_dsl = pytest.mark.skipif(not ARC3.exists(), reason=f"{ARC3} not found")

STRIPES = np.tile(np.arange(10) % 2, (10, 1))
# 0 flip left-right, 1 flip up-down, 2 add 1 modulo 5, 3 add 2 modulo 5, 4 transpose, 5 all cells replaced by a fixed striped grid
OPERATIONS = [np.fliplr, np.flipud, lambda g: (g + 1) % 5, lambda g: (g + 2) % 5, np.transpose, lambda g: STRIPES]


def fake_run(action, grid):
    return np.ascontiguousarray(OPERATIONS[int(action[0])](grid))


@pytest.fixture
def tiny_actions(monkeypatch):
    monkeypatch.setattr(puzzles, "NUM_ACTIONS", len(OPERATIONS))
    monkeypatch.setattr(puzzles, "ACTIONS", torch.tensor([(i, 0, 0) for i in range(len(OPERATIONS))]))


def puzzle_from(program, count=4, seed=0):
    rng = np.random.default_rng(seed)
    grids = [torch.from_numpy(rng.integers(0, 5, size=(10, 10))).long() for _ in range(count)]
    outputs = [puzzles.run_program(fake_run, program, g) for g in grids]
    return {"program": program, "inputs": torch.stack(grids[:-1]), "outputs": torch.stack(outputs[:-1]),
            "test_input": grids[-1], "test_output": outputs[-1]}


def test_overwritten_first_step_is_not_necessary(tiny_actions):
    """A transpose followed by a replacement of every cell: the transpose changes nothing about the output."""
    puzzle = puzzle_from([4, 5])
    assert not puzzles.every_step_needed(puzzle, fake_run)
    assert suite.first_failed_filter(puzzle, fake_run) == "necessity"


def test_cancelling_flips_are_rejected(tiny_actions):
    """Flip, add 1, flip back is adding 1: every deletion changes the output, but one action reproduces it."""
    puzzle = puzzle_from([0, 2, 0])
    assert puzzles.every_step_needed(puzzle, fake_run)
    assert suite.first_failed_filter(puzzle, fake_run) == "exact"


def test_a_program_with_every_step_needed_passes(tiny_actions):
    puzzle = puzzle_from([0, 4, 2])
    assert puzzles.every_step_needed(puzzle, fake_run)
    assert suite.first_failed_filter(puzzle, fake_run) is None


def test_truncated_keeps_the_first_pairs_only(tiny_actions):
    puzzle = puzzle_from([2], count=6)
    view = puzzles.truncated(puzzle, 2)
    assert torch.equal(view["inputs"], puzzle["inputs"][:2]) and torch.equal(view["outputs"], puzzle["outputs"][:2])
    assert torch.equal(view["test_input"], puzzle["test_input"])


@needs_dsl
def test_candidates_are_deterministic_and_follow_the_step_rules(monkeypatch):
    monkeypatch.setattr(suite, "ARC3", str(ARC3))
    run, _ = suite.load_dsl(str(ARC3))
    for depth in (1, 2):
        for index in range(3):
            first, second = suite.build_candidate(depth, index, run), suite.build_candidate(depth, index, run)
            assert first[0] == second[0] and first[1] == second[1]
            if first[2] is not None:
                assert all(torch.equal(first[2][key], second[2][key]) for key in ("inputs", "outputs", "test_input", "test_output"))
    assert suite.build_candidate(1, 0, run)[2]["program"] != suite.build_candidate(1, 1, run)[2]["program"]
    pool = puzzles.fresh_grids(suite.POOL, [suite.SUITE_SEED, 3, 0, 0], str(ARC3))
    puzzle = puzzles.make_irreducible_candidate(pool, 3, [suite.SUITE_SEED, 3, 0, 1], run, suite.EXAMPLES)
    assert puzzle is not None and len(puzzle["program"]) == 3 and len(puzzle["inputs"]) == suite.EXAMPLES
    grids = [*puzzle["inputs"], puzzle["test_input"]]
    assert all(puzzles.colour_count(g) >= 2 for g in grids)
    for action in puzzle["program"]:
        nxt = [puzzles.apply(run, action, g) for g in grids]
        assert all(not torch.equal(n, g) and puzzles.colour_count(n) >= 2 for n, g in zip(nxt, grids))
        grids = nxt
    assert torch.equal(torch.stack(grids[:-1]), puzzle["outputs"]) and torch.equal(grids[-1], puzzle["test_output"])
