"""Cost curves and their intervals (src/dreamer/search/curves.py)."""
import math

import numpy as np

from src.dreamer.search import curves


def row(i, solved, seconds, runs=0):
    return {"id": str(i), "solved": solved, "found": solved,
            "at_found": {"seconds": seconds, "interpreter_runs": runs, "network_passes": 0, "nodes_expanded": 1} if solved else None}


def test_cost_is_infinite_when_unsolved_and_success_counts_within_budget():
    rows = [row(0, True, 1.0), row(1, True, 5.0), row(2, False, None), {**row(3, True, 2.0), "solved": False}]
    values = curves.costs(rows)
    assert math.isinf(values[2]) and math.isinf(values[3])     # found but not solved counts as unsolved
    assert curves.success(values, 0.5) == 0 and curves.success(values, 1.0) == 0.25 and curves.success(values, 10) == 0.5


def test_the_fifty_percent_point_is_censored_below_half():
    assert curves.median_cost(curves.costs([row(0, True, 1.0), row(1, True, 3.0), row(2, False, None), row(3, False, None)])) == 3.0
    assert curves.median_cost(curves.costs([row(0, True, 1.0), row(1, False, None), row(2, False, None)])) is None
    assert curves.median_cost(curves.costs([row(0, True, 1.0), row(1, True, 2.0), row(2, False, None)])) == 2.0


def test_paired_bootstrap_is_paired_and_brackets_the_point():
    rng = np.random.default_rng(1)
    a = [row(i, bool(rng.random() < 0.7), float(rng.random() * 10)) for i in range(60)]
    b = [row(i, r["solved"], r["at_found"]["seconds"] * 2 if r["solved"] else None) for i, r in enumerate(a)]
    out = curves.bootstrap({"environment": a, "gradient": b}, [1, 5, 20], resamples=300)
    cell = out["arms"]["gradient"]
    assert out["puzzles"] == 60
    for point, lo, hi in zip(cell["minus_reference"], cell["minus_reference_lo"], cell["minus_reference_hi"]):
        assert lo <= point <= hi and point <= 0                   # twice as slow can only lose
    assert cell["minus_reference"][-1] == 0                       # at 20 s both have solved everything they solve
    assert cell["minus_reference_lo"][-1] == cell["minus_reference_hi"][-1] == 0   # pairing: identical outcomes, no spread


def test_only_puzzles_every_arm_has_are_compared():
    a = [row(i, True, 1.0) for i in range(5)]
    b = [row(i, True, 1.0) for i in range(3)]
    assert curves.bootstrap({"environment": a, "floor": b}, [2], resamples=10)["puzzles"] == 3
