"""Shortcuts along a hidden program: an upper bound on a puzzle's true distance that does not use any search arm.

The hidden program visits joint states s_0, ..., s_d of the three example grids. A *shortcut* from s_i to s_j is one
action, or two actions, that map s_i to s_j while the hidden program takes j - i > its length. The shortest path from
s_0 to s_d over the program's own steps plus every shortcut is a program that reproduces the examples. Its length is
an upper bound on the true distance; the certified lower bound is 4 (`depth_suite.CERTIFIED_SHORTEST` + 1).

The intermediate state of a two-action shortcut must not be one colour, and neither may any state it reaches: the same
rule as the tree's children, so a reduced program is one the tree could find.
"""
from typing import Dict, List, Tuple

import numpy as np

from . import depth_suite as ds


def hidden_states(interp, puzzle) -> List[List[np.ndarray]]:
    """s_0 .. s_d on the example grids."""
    grids = [np.asarray(g, dtype=np.int8) for g in puzzle["inputs"]]
    states = [grids]
    for action in puzzle["program"]:
        triple = interp.decode_index(int(action))
        grids = [interp.apply(g, triple) for g in grids]
        states.append(grids)
    return states


def _children(interp, state):
    """Distinct joint children that are not one colour: {key: (action, grids)}."""
    results = [interp.apply_all(g) for g in state]
    out, seen_ids = {}, set()
    for action in range(interp.num_actions):
        child = tuple(r[action] for r in results)
        if any(c is None for c in child):
            continue
        ids = tuple(id(c) for c in child)
        if ids in seen_ids:
            continue
        seen_ids.add(ids)
        if any(ds.one_colour(c) for c in child):
            continue
        key = ds.key_of(child)
        if key not in out:
            out[key] = (action, list(child))
    return out


def shortcuts_from(interp, states, i) -> Dict[int, List[int]]:
    """{j: actions} for every j > i + 1 reachable from s_i in one action, and every j > i + 2 in two."""
    keys = [ds.key_of(s) for s in states]
    first = {}
    for j in range(i + 3, len(states)):
        first.setdefault(ds.key_of(states[j][:1]), []).append(j)
    children = _children(interp, states[i])
    found: Dict[int, List[int]] = {}
    for j in range(i + 2, len(states)):
        if keys[j] in children:
            found[j] = [children[keys[j]][0]]
    if not first:
        return found
    for action, child in children.values():
        results = interp.apply_all(child[0])
        checked = {}
        for second, out in enumerate(results):
            if out is None:
                continue
            hit = checked.get(id(out))
            if hit is None:
                hit = checked[id(out)] = first.get(ds.key_of([out]), [])
            for j in hit:
                if j in found:
                    continue
                triple = interp.decode_index(second)
                rest = [interp.apply(g, triple) for g in child[1:]]
                if all(r is not None for r in rest) and ds.key_of([out] + rest) == keys[j]:
                    found[j] = [action, second]
    return found


def reduce_program(interp, puzzle) -> Tuple[List[int], Dict[int, Dict[int, List[int]]]]:
    """(the shortest program over the hidden steps and every shortcut, the shortcuts found from each state)."""
    states = hidden_states(interp, puzzle)
    d = len(states) - 1
    edges = {i: {i + 1: [int(puzzle["program"][i])]} for i in range(d)}
    found = {}
    for i in range(d - 1):
        found[i] = shortcuts_from(interp, states, i)
        for j, actions in found[i].items():
            edges[i][j] = actions
    best = [None] * (d + 1)
    best[0] = []
    for i in range(d):
        if best[i] is None:
            continue
        for j, actions in edges[i].items():
            path = best[i] + actions
            if best[j] is None or len(path) < len(best[j]):
                best[j] = path
    return best[d], found
