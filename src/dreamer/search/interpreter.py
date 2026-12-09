"""The real arc3 interpreter, as one callable, and the action numbering every search shares."""
import pathlib
import sys

import torch

from src.dreamer.actions import COLOUR_FNS, NUM_C, NUM_S, NUM_T, SELECTION_FNS, TRANSFORM_FNS

NUM_ACTIONS = NUM_C * NUM_S * NUM_T
# Action number a = (colour * NUM_S + selection) * NUM_T + transform, row a of ACTIONS = (colour, selection, transform).
ACTIONS = torch.tensor([(c, s, t) for c in range(NUM_C) for s in range(NUM_S) for t in range(NUM_T)])


def action_index(colour, selection, transform):
    return (colour * NUM_S + selection) * NUM_T + transform


def check_against_arc3():
    """Raise if arc3's default preset is not the one src/dreamer/actions.py (and so the numbering and the configs) describes."""
    from action_config import PRESETS
    live = {category: [f["name"] for f in PRESETS["default"][category]] for category in ("colour", "selection", "transform")}
    expected = {"colour": COLOUR_FNS, "selection": SELECTION_FNS, "transform": TRANSFORM_FNS}
    if live != expected:
        changed = [category for category in expected if live[category] != expected[category]]
        raise RuntimeError(f"arc3's default preset differs from src/dreamer/actions.py in {changed}; update actions.py, "
                           "configs/base.yaml and data/action_semantics.json together, and rebuild buffers and networks")


def load_dsl(arc3="arc3"):
    """Returns (run, unpad). run((c, s, t), padded_grid) is the interpreter's output, or None if it raises."""
    sys.path.insert(0, str(pathlib.Path(arc3).resolve()))
    from action_space import ARCActionSpace
    from dsl.utils.padding import unpad_grid
    space = ARCActionSpace(preset="default", mode="factorized")
    check_against_arc3()

    def run(action, grid):
        c, s, t = (int(x) for x in action)
        colour_fn, select_fn, transform_fn = space.decode({"colour": c, "selection": s, "transform": t})
        inner = unpad_grid(grid)
        try:
            return transform_fn(inner, select_fn(inner, colour_fn(inner)))
        except Exception:
            return None
    return run, unpad_grid


def pad10(grid):
    """A grid padded with -1 to the 10 x 10 canvas, as a long tensor."""
    out = torch.full((10, 10), -1, dtype=torch.long)
    out[:grid.shape[0], :grid.shape[1]] = torch.as_tensor(grid).long()
    return out
