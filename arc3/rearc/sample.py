"""Draw one (input, output) pair from a re-ARC generator: seeded per call, guarded against exceptions and runaway loops."""
from __future__ import annotations

import random
import signal
from typing import Dict, Tuple

import numpy as np

_GENERATORS = None


class DrawFailed(Exception):
    """The generator raised, timed out, or returned something that is not a pair of grids."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def generators() -> Dict[str, callable]:
    """Task id -> generator function (400 of them). Imported on first use: the module is 15,000 lines."""
    global _GENERATORS
    if _GENERATORS is None:
        from rearc.generators import generators as table
        _GENERATORS = {name[len("generate_"):]: function for name, function in table.items()}
    return _GENERATORS


def task_ids():
    return sorted(generators())


def call_ceiling(key: str, low: float, high: float) -> float:
    """The difficulty ceiling of one call, drawn from [low, high] by `key` alone (so a call is reproducible from its key)."""
    return low + (high - low) * random.Random(f"ceiling:{key}").random()


def _on_alarm(signum, frame):
    raise TimeoutError


def draw_pair(task_id: str, key: str, diff_lb: float, diff_ub: float, timeout: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
    """One pair from the generator of `task_id`. `key` is any string; the same key gives the same pair.

    The generators draw from Python's global `random`, so it is seeded here on every call from `key`. Raises DrawFailed.
    """
    function = generators()[task_id]
    random.seed(f"rearc:{task_id}:{key}:{diff_lb}:{diff_ub}")
    previous = signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        pair = function(diff_lb, diff_ub)
        grids = []
        for name in ("input", "output"):
            grid = np.array(pair[name], dtype=np.int64)
            if grid.ndim != 2 or grid.size == 0 or grid.min() < 0 or grid.max() > 9:
                raise DrawFailed(f"bad {name} grid")
            grids.append(grid.astype(np.int8))
        return grids[0], grids[1]
    except DrawFailed:
        raise
    except TimeoutError:
        raise DrawFailed("timeout")
    except RecursionError:
        raise DrawFailed("recursion")
    except Exception as error:
        raise DrawFailed(type(error).__name__)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
