"""
The reward of one environment step, as a pure function of the grid before the
action, the grid after it, and the target.

It lives outside `ARCEnv` so that one definition serves the environment, the
data loader (buffers store transitions, not rewards) and the search. Changing a
constant or the formula means a new `REWARD_VERSION`; the constants in force go
into every data manifest through `RewardConfig.manifest()`.

Version v1 is the reward the environment has always had:

* progress is the change in `maximum_overlap` (the best sliding match of the
  target over the grid, as a fraction of the target's area) times `scale`;
* a step that leaves the grid unchanged costs `no_change_penalty`;
* a step whose progress is not positive costs `step_penalty`, plus
  `shape_penalty` while the shape differs from the target's;
* reaching the target adds `completion_bonus`; a one-colour grid that is not the
  target costs `trunc_penalty` (and truncates the episode).

Known properties, kept on purpose (author's decision, 2026-10-29): the overlap
reads 1.0 for a grid that contains the target without being equal to it, the
step penalty is not charged on improving steps, and the return depends on the
path as well as on the end grid (docs/PLAN.md, E3 and E13).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple

import numpy as np

REWARD_VERSION = "v1"


@dataclass(frozen=True)
class RewardConfig:
    scale: int = 100
    step_penalty: int = 1
    shape_penalty: int = 1
    no_change_penalty: int = 5
    trunc_penalty: int = 100
    completion_bonus: int = 25

    def manifest(self) -> Dict[str, Any]:
        return {"version": REWARD_VERSION, **asdict(self)}


def maximum_overlap(arr1: np.ndarray, arr2: np.ndarray) -> float:
    """
    Return the highest fraction of cells that match when `arr2` is slid over
    `arr1` in every possible position (4‑connected translations, no rotations).

    The function is intentionally simple & robust; performance is fine for the
    ≤ 30×30 grids typical of ARC.  Vectorised rewrite can be added later.
    """
    h1, w1 = arr1.shape
    h2, w2 = arr2.shape

    # fast path – equal shapes
    if (h1, w1) == (h2, w2):
        return float(np.mean(arr1 == arr2))

    best = 0
    for dy in range(-h2 + 1, h1):
        r1s = max(0,  dy)
        r1e = min(h1, dy + h2)
        r2s = max(0, -dy)
        r2e = r2s + (r1e - r1s)

        for dx in range(-w2 + 1, w1):
            c1s = max(0,  dx)
            c1e = min(w1, dx + w2)
            c2s = max(0, -dx)
            c2e = c2s + (c1e - c1s)

            overlap = np.sum(arr1[r1s:r1e, c1s:c1e] ==
                             arr2[r2s:r2e, c2s:c2e])
            if overlap > best:
                best = overlap

    return best / arr2.size


def same_grid(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b))


def step_outcome(
    prev: np.ndarray,
    nxt: np.ndarray,
    target: np.ndarray,
    config: RewardConfig = RewardConfig(),
) -> Tuple[float, bool, bool]:
    """
    Return (reward, terminated, truncated) for a step from `prev` to `nxt`.

    All three grids are unpadded 2-D arrays.
    """
    if same_grid(nxt, prev):
        reward = -config.no_change_penalty
    else:
        prev_overlap = maximum_overlap(prev, target)
        curr_overlap = maximum_overlap(nxt, target)
        reward = (curr_overlap - prev_overlap) * config.scale
        if reward <= 0:
            reward -= config.step_penalty
            if nxt.shape != target.shape:
                reward -= config.shape_penalty

    terminated = same_grid(nxt, target)
    truncated = bool(len(np.unique(nxt)) == 1)   # all one colour

    if terminated:
        reward += config.completion_bonus
    if truncated and not terminated:
        reward -= config.trunc_penalty

    return float(reward), terminated, truncated
