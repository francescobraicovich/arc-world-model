"""Names of the DSL functions behind each action index, for arc3's `default` preset.

Copied from arc3's `action_config.py` so that reports can say "flip_vertical"
rather than "transform 14". Index order is the preset's order, which is what the
buffers store. The preset used to list the `colour` selection twice (old indices 1 and 3); the duplicate
was removed on 2026-10-30, so a selection number from a buffer made before then must go through
`OLD_SELECTION_TO_NEW` (src/dreamer/data/buffer.py).

These lengths are the one source of the action sizes: the interpreter and the relaxation code read them, a test
checks configs/base.yaml against them, and `load_dsl` raises if arc3's default preset disagrees.
"""
COLOUR_FNS = (
    ["most_common", "least_common"]
    + [f"{rank}_most_common" for rank in
       ("second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")]
    + ["most_independent_cells", "second_most_independent_cells", "third_most_independent_cells"]
    + [f"colour_{c}" for c in range(11)]
)
SELECTION_FNS = ["all_cells", "colour", "contact4_2", "independent_cells_4", "grid_border"]
TRANSFORM_FNS = (
    ["rotate_180", "rotate_90"]
    + [f"new_colour_{c}" for c in range(11)]
    + ["move_down_superfluid", "flip_vertical", "flip_horizontal", "background_colour", "invert_colors"]
)


def transform_family(index):
    """`new_colour_3` -> `new_colour`; every other transform is its own family."""
    name = TRANSFORM_FNS[index]
    return "new_colour" if name.startswith("new_colour") else name


NUM_C, NUM_S, NUM_T = len(COLOUR_FNS), len(SELECTION_FNS), len(TRANSFORM_FNS)
