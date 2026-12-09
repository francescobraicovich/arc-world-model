"""The node-level check of question B (arc3 docs/project/plan.md 7.4 and 7.5): does an arm's candidate set contain the
children that matter?

At a node, the environment's full expansion gives every distinct useful child and its true reward (summed over the
examples). An arm's candidate set is the K distinct useful children its ordering yields in the interpreter. The check:
of the five children with the highest true reward, how many are in the set. Reward v1 ties often (every step that does
not improve costs the same), so the top five is read with ties at the fifth value broken uniformly at random, and the
overlap is its expectation. Chance is K random distinct children of the N: min(5, N) * min(K, N) / N.
"""
from __future__ import annotations

from typing import Dict, Iterable

TOP = 5


def top_overlap(rewards: Dict[bytes, float], chosen: Iterable[bytes], top: int = TOP) -> float:
    """Expected number of `chosen` children in a top-`top` by reward, ties at the cut broken uniformly at random."""
    chosen = set(chosen) & set(rewards)
    if len(rewards) <= top:
        return float(len(chosen))
    cut = sorted(rewards.values(), reverse=True)[top - 1]
    above = {k for k, v in rewards.items() if v > cut}
    tied = {k for k, v in rewards.items() if v == cut}
    return len(chosen & above) + len(chosen & tied) * (top - len(above)) / len(tied)


def chance_overlap(children: int, count: int, top: int = TOP) -> float:
    """The same expectation for `count` distinct children drawn uniformly from `children`."""
    if children == 0:
        return 0.0
    return min(top, children) * min(count, children) / children


def top_size(children: int, top: int = TOP) -> int:
    return min(top, children)
