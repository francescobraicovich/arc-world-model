"""
The DSL as a pure function of (grid, action): what the data generator, the validation and the depth fields all run.

`ARCEnv.step` does the same thing and adds the reward bookkeeping; this skips the environment (which loads a challenge
corpus and pads every grid) so that expanding thousands of actions is as cheap as the DSL itself. The validation checks
the two against each other (`buffer/validate_data_v2.py`).
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from action_space import ARCActionSpace
from action_config import PRESETS

Action = Tuple[int, int, int]                  # (colour function, selection function, transform function)


class Interpreter:
    def __init__(self, preset: str = "default"):
        self.preset = preset
        space = ARCActionSpace(preset=preset, mode="factorized")
        self._colour, self._select, self._transform = space._lib_c, space._lib_s, space._lib_t
        self.sizes = (len(self._colour), len(self._select), len(self._transform))
        self.num_actions = self.sizes[0] * self.sizes[1] * self.sizes[2]

    def decode_index(self, index: int) -> Action:
        """Action number -> (colour, selection, transform); the inverse of `encode`."""
        _, select_size, transform_size = self.sizes
        colour, rest = divmod(index, select_size * transform_size)
        select, transform = divmod(rest, transform_size)
        return colour, select, transform

    def encode(self, action: Action) -> int:
        _, select_size, transform_size = self.sizes
        return (action[0] * select_size + action[1]) * transform_size + action[2]

    def run(self, grid: np.ndarray, action: Action) -> Optional[Tuple[int, np.ndarray, np.ndarray]]:
        """(colour, selection mask, next grid) for one action on an unpadded grid, or None if the DSL raises.

        The next grid is int8 and has the shape of `grid` (no action changes a grid's shape).
        """
        colour_index, select_index, transform_index = action
        try:
            colour = self._colour[colour_index](grid)
            mask = self._select[select_index](grid, colour)
            result = np.asarray(self._transform[transform_index](grid, mask))
        except Exception:
            return None
        return int(colour), np.asarray(mask, dtype=bool), result.astype(np.int8)

    def apply(self, grid: np.ndarray, action: Action) -> Optional[np.ndarray]:
        out = self.run(grid, action)
        return None if out is None else out[2]

    def apply_all(self, grid: np.ndarray) -> List[Optional[np.ndarray]]:
        """The next grid of every action on `grid`, in action-number order (None where the DSL raises).

        Equal, byte for byte, to `[self.apply(grid, self.decode_index(i)) for i in range(self.num_actions)]`
        (tests/test_interpreter_apply_all.py), and about 20 times faster on ARC-sized grids: each colour function runs
        once, each selection once per colour, and each transform once per *distinct* selection mask, because a transform
        reads only the grid and the mask. A median grid gives about 8 distinct masks for the 115 (colour, selection)
        pairs. The search's environment arm expands nodes with this; it is the same function as `apply`, only cached.
        Actions with the same mask share their result arrays, so the arrays are read-only.
        """
        colour_size, select_size, transform_size = self.sizes
        out: List[Optional[np.ndarray]] = [None] * self.num_actions
        by_mask: Dict[bytes, List[Optional[np.ndarray]]] = {}
        for colour_index in range(colour_size):
            try:
                colour = self._colour[colour_index](grid.copy())
            except Exception:
                continue
            for select_index in range(select_size):
                try:
                    mask = np.asarray(self._select[select_index](grid.copy(), colour))
                except Exception:
                    continue
                key = mask.dtype.str.encode() + np.asarray(mask.shape, dtype=np.int16).tobytes() + mask.tobytes()
                results = by_mask.get(key)
                if results is None:
                    results = []
                    for transform_index in range(transform_size):
                        try:
                            result = np.asarray(self._transform[transform_index](grid.copy(), mask.copy())).astype(np.int8)
                        except Exception:
                            result = None
                        else:
                            result.flags.writeable = False
                        results.append(result)
                    by_mask[key] = results
                first = (colour_index * select_size + select_index) * transform_size
                out[first:first + transform_size] = results
        return out

    def run_program(self, grid: np.ndarray, program) -> Optional[np.ndarray]:
        """The grid after applying every action of `program` in turn, or None if the DSL raises on the way."""
        for action in program:
            grid = self.apply(grid, action)
            if grid is None:
                return None
        return grid

    def manifest(self) -> dict:
        """What the action numbers mean: the function names and arguments of the preset, and a fingerprint of them."""
        functions = {category: [[entry["name"], dict(entry.get("kwargs") or {})] for entry in PRESETS[self.preset][category]]
                     for category in ("colour", "selection", "transform")}
        text = json.dumps(functions, sort_keys=True)
        return {"preset": self.preset, "sizes": dict(zip(("colour", "selection", "transform"), self.sizes)),
                "functions": functions, "fingerprint": hashlib.sha256(text.encode()).hexdigest()[:16]}


def same_grid(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b))


def is_one_colour(grid: np.ndarray) -> bool:
    return grid.size > 0 and bool(grid.min() == grid.max())


def grid_hash(*grids: np.ndarray) -> int:
    """A signed 64-bit hash of grids, shapes included (a 2 x 4 and a 4 x 2 grid of the same cells differ)."""
    digest = hashlib.blake2b(digest_size=8)
    for grid in grids:
        digest.update(np.asarray(grid.shape, dtype=np.int16).tobytes())
        digest.update(np.ascontiguousarray(grid, dtype=np.int8).tobytes())
    return int.from_bytes(digest.digest(), "little", signed=True)
