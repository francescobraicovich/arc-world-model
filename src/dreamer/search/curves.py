"""Cost curves of the tree runs and their intervals (arc3 docs/project/decisions.md, "Steps 8 and 9").

A run row is one puzzle searched by one arm (`scripts/search/run_tree_search.py`). Its cost to solve, in seconds,
interpreter runs or network passes, is the cost logged when the program was found, if the program also solved the test,
and infinite otherwise. Success at budget X is the share of puzzles whose cost to solve is at most X. The 50% point is
the median cost to solve, unsolved counting as infinite; it is censored (None) when fewer than half are solved. Intervals
are a paired bootstrap over the puzzles: one resample of puzzle ids is applied to every arm.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

KEYS = {"seconds": "seconds", "runs": "interpreter_runs", "passes": "network_passes", "nodes": "nodes_expanded"}


def cost_to_solve(row: dict, key: str = "seconds") -> float:
    if not row["solved"]:
        return math.inf
    return float(row["at_found"][KEYS.get(key, key)])


def costs(rows: Sequence[dict], key: str = "seconds") -> np.ndarray:
    return np.array([cost_to_solve(r, key) for r in rows], dtype=float)


def success(values: np.ndarray, budget: float) -> float:
    return float(np.mean(values <= budget)) if len(values) else float("nan")


def median_cost(values: np.ndarray) -> Optional[float]:
    """The 50% point: the smallest cost at which at least half are solved, or None (censored)."""
    if not len(values):
        return None
    ordered = np.sort(values)
    need = math.ceil(len(values) / 2)
    point = ordered[need - 1]
    return None if math.isinf(point) else float(point)


def paired(rows_by_arm: Dict[str, List[dict]]):
    """Rows keyed by puzzle id for each arm, restricted to the puzzles every arm has."""
    by_id = {arm: {r["id"]: r for r in rows} for arm, rows in rows_by_arm.items()}
    common = sorted(set.intersection(*(set(v) for v in by_id.values()))) if by_id else []
    return {arm: {i: by_id[arm][i] for i in common} for arm in by_id}, common


def bootstrap(rows_by_arm: Dict[str, List[dict]], budgets: Sequence[float], key: str = "seconds", reference: str = "environment",
              resamples: int = 2000, seed: int = 0) -> dict:
    """Success at each budget per arm, its difference from `reference`, and the 50% point, with 95% paired intervals."""
    table, ids = paired(rows_by_arm)
    if not ids:
        return {"puzzles": 0}
    values = {arm: np.array([cost_to_solve(table[arm][i], key) for i in ids]) for arm in table}
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(ids), size=(resamples, len(ids)))
    out = {"puzzles": len(ids), "budgets": list(budgets), "arms": {}}
    for arm, v in values.items():
        point = [success(v, b) for b in budgets]
        sample = np.array([[np.mean(v[d] <= b) for b in budgets] for d in draws])
        medians = [median_cost(v[d]) for d in draws]
        finite = [m for m in medians if m is not None]
        cell = {"success": point, "success_lo": np.percentile(sample, 2.5, axis=0).tolist(),
                "success_hi": np.percentile(sample, 97.5, axis=0).tolist(), "median": median_cost(v),
                "median_censored_share": 1 - len(finite) / resamples,
                "median_lo": float(np.percentile(finite, 2.5)) if len(finite) == resamples else None,
                "median_hi": float(np.percentile(finite, 97.5)) if len(finite) == resamples else None}
        if reference in values and arm != reference:
            r = values[reference]
            diff = np.array([[np.mean(v[d] <= b) - np.mean(r[d] <= b) for b in budgets] for d in draws])
            cell["minus_reference"] = [success(v, b) - success(r, b) for b in budgets]
            cell["minus_reference_lo"] = np.percentile(diff, 2.5, axis=0).tolist()
            cell["minus_reference_hi"] = np.percentile(diff, 97.5, axis=0).tolist()
        out["arms"][arm] = cell
    return out


def log_grid(low: float, high: float, points: int = 20) -> List[float]:
    return np.geomspace(low, high, points).tolist()
