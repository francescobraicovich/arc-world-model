"""`Interpreter.apply_all` (the cached expansion the search's environment arm uses) equals `apply`, action by action.

The cache runs each transform once per distinct selection mask. If a transform read anything but the grid and the mask,
or changed its inputs in place, the two would differ on some grid; this compares every action on grids of every source
the search uses (random grids, re-ARC grids, real ARC grids), byte for byte, failures included.
"""
import numpy as np
import pytest

from buffer import data_v2
from buffer.generation_core import sample_random_grid
from buffer.interpreter import Interpreter, is_one_colour
from rearc.sample import DrawFailed, draw_pair


@pytest.fixture(scope="module")
def interp():
    return Interpreter("default")


def grids():
    rng = np.random.default_rng(7)
    out = [sample_random_grid(rng, 5, 5, 4, max_size=10) for _ in range(25)]
    out.append(np.zeros((3, 3), dtype=np.int8))                       # one colour: many selections are empty
    out.append(np.arange(100, dtype=np.int8).reshape(10, 10) % 10)    # every colour, full canvas
    cfg = data_v2.load_config()
    tasks = data_v2.load_rearc_tasks(cfg)["tasks"]["val"][:8]
    for index, task in enumerate(tasks):
        try:
            pair = draw_pair(task, f"apply_all:{index}", 0.0, 0.3, 5.0)
        except DrawFailed:
            continue
        out += [g for g in pair if max(g.shape) <= 10]
    return out


def test_apply_all_equals_apply(interp):
    checked = 0
    for grid in grids():
        grid = np.asarray(grid, dtype=np.int8)
        before = grid.copy()
        cached = interp.apply_all(grid)
        assert np.array_equal(grid, before), "apply_all changed its input"
        assert len(cached) == interp.num_actions
        for index in range(interp.num_actions):
            naive = interp.apply(grid.copy(), interp.decode_index(index))
            if naive is None:
                assert cached[index] is None, index
            else:
                assert cached[index] is not None, index
                assert cached[index].dtype == naive.dtype and cached[index].shape == naive.shape
                assert cached[index].tobytes() == naive.tobytes(), index
        checked += 1
    assert checked >= 30


def test_apply_all_results_are_read_only(interp):
    """Actions that share a mask share one result array, so the arrays are read-only: a caller cannot change another's."""
    rng = np.random.default_rng(1)
    grid = sample_random_grid(rng, 5, 5, 4, max_size=10)
    while is_one_colour(grid):
        grid = sample_random_grid(rng, 5, 5, 4, max_size=10)
    cached = interp.apply_all(grid)
    results = [g for g in cached if g is not None]
    assert results and not any(g.flags.writeable for g in results)
    with pytest.raises(ValueError):
        results[0][...] = 9
