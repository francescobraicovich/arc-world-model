"""DSL and action-space defects fixed or pinned on 2026-10-30 (docs/PLAN.md, E5 to E7)."""
import numpy as np

from action_config import PRESETS
from action_space import ARCActionSpace
from dsl.transform import GridTransformer


# ---- E5: rotate_90 / rotate_270 are defined for square bounding boxes only -------------------------------- #
def test_e5_rotate_90_turns_a_square_block_and_leaves_a_non_square_one_alone():
    """Pinned as the intended rule: a 90-degree turn of a non-square block has no canonical place on the grid
    (the centres differ by half a cell when the sides differ by an odd number), so it is a no-op. How often
    that costs expressivity is read off the coverage table, which decides whether to add a convention."""
    grid = np.zeros((5, 5), dtype=int)
    grid[1:3, 1:3] = [[1, 2], [3, 4]]
    square = grid != 0
    turned = GridTransformer.rotate_90(grid, square)
    assert (turned[1:3, 1:3] == np.rot90([[1, 2], [3, 4]], 1)).all()

    wide = np.zeros((5, 5), dtype=int)
    wide[1, 1:4] = [1, 2, 3]
    assert np.array_equal(GridTransformer.rotate_90(wide, wide != 0), wide)
    assert np.array_equal(GridTransformer.rotate_270(wide, wide != 0), wide)
    assert not np.array_equal(GridTransformer.rotate_180(wide, wide != 0), wide), "180 degrees uses the rectangle"


# ---- E6: one slide implementation, the one that stacks like gravity ------------------------------------- #
def _fall(grid):
    return GridTransformer.move_down_superfluid(grid, grid == grid.max())


def test_e6_scattered_cells_stack_at_the_bottom_of_their_columns():
    grid = np.zeros((6, 4), dtype=int)
    grid[0, 0] = grid[2, 0] = grid[1, 2] = grid[3, 3] = 1
    expected = np.zeros((6, 4), dtype=int)
    expected[4:, 0] = 1
    expected[5, 2] = expected[5, 3] = 1
    assert np.array_equal(_fall(grid), expected)


def test_e6_cells_stack_on_an_obstacle():
    grid = np.zeros((6, 4), dtype=int)
    grid[0, 0] = grid[2, 0] = 1
    grid[4, 0] = 2
    out = GridTransformer.move_down_superfluid(grid, grid == 1)
    assert out[:, 0].tolist() == [0, 0, 1, 1, 2, 0]


def test_e6_a_block_keeps_its_size_when_it_falls():
    grid = np.zeros((6, 4), dtype=int)
    grid[0:2, 1:3] = 3
    expected = np.zeros((6, 4), dtype=int)
    expected[4:6, 1:3] = 3
    assert np.array_equal(_fall(grid), expected)


def test_e6_the_unfinished_slide_new_is_gone():
    """slide_new turned a 2 x 2 block into a single row (it lost cells); only the working implementation is kept."""
    assert not hasattr(GridTransformer, "slide_new") and not hasattr(GridTransformer, "slide_old")
    assert hasattr(GridTransformer, "slide")


# ---- E7: no function listed twice -------------------------------------------------------------------- #
def test_e7_the_default_space_is_23_by_5_by_18():
    assert ARCActionSpace(preset="default", mode="factorized").sizes == {"colour": 23, "selection": 5, "transform": 18}


def test_e7_no_preset_lists_a_function_twice():
    for preset_name, preset in PRESETS.items():
        for category, functions in preset.items():
            names = [(f["name"], tuple(sorted(f["kwargs"].items()))) for f in functions]
            assert len(names) == len(set(names)), f"{preset_name}/{category} lists a function twice"


def test_e7_no_two_selections_give_the_same_mask_on_every_grid():
    space = ARCActionSpace(preset="default", mode="factorized")
    rng = np.random.default_rng(0)
    grids = [rng.integers(0, 4, size=(int(rng.integers(3, 9)), int(rng.integers(3, 9)))) for _ in range(30)]
    signatures = []
    for select in space._lib_s:
        signature = []
        for grid in grids:
            for colour_index in (0, 1, 12, 13):
                colour = space._lib_c[colour_index](grid)
                signature.append(select(grid, colour).tobytes())
        signatures.append(tuple(signature))
    assert len(set(signatures)) == len(signatures)
