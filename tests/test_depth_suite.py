"""The depth-stratified puzzles and the shared best-first tree (src/dreamer/search/depth_suite.py, tree.py)."""
import numpy as np
import pytest

from src.dreamer.search import depth_suite as ds
from src.dreamer.search import tree

ARC_DIR = "/Users/francescobraicovich/Documents/Progetti/Hephaestus/ARC/data/RAW_DATA_DIR/arc-prize-2024"


@pytest.fixture(scope="module")
def interp():
    return ds.interpreter()


def random_starts(seed, count=4):
    ds.arc3_path()
    from buffer.generation_core import sample_random_grid
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        grid = np.asarray(sample_random_grid(rng, 5, 5, 4, max_size=10), dtype=np.int8)
        if not ds.one_colour(grid):
            out.append(grid)
    return out


def make_puzzle(interp, depth, seed):
    starts = random_starts(seed)
    program, states = ds.draw_program(interp, starts, depth, np.random.default_rng(seed))
    return {"inputs": starts[:3], "outputs": states[-1][:3], "test_input": starts[3], "test_output": states[-1][3],
            "program": program, "seed": [seed]}


def test_key_round_trip():
    grids = [np.arange(6, dtype=np.int8).reshape(2, 3), np.zeros((4, 1), dtype=np.int8)]
    back = tree.decode(ds.key_of(grids))
    assert all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(grids, back))
    assert ds.key_of(grids) != ds.key_of([grids[0].reshape(3, 2), grids[1]])


def test_draw_program_rules(interp):
    starts = random_starts(3)
    program, states = ds.draw_program(interp, starts, 5, np.random.default_rng(3))
    assert len(program) == 5 and len(states) == 6
    keys = [ds.key_of(s) for s in states]
    assert len(set(keys)) == len(keys), "the joint state returned to an earlier one"
    for before, after in zip(states, states[1:]):
        assert all(not ds.same(a, b) for a, b in zip(after, before)), "a step left a grid unchanged"
        assert not any(ds.one_colour(g) for g in after)
    for grid, want in zip(starts, states[-1]):
        assert ds.same(ds.run_program(interp, program, grid), want)


def test_pruned_length_finds_a_redundant_step(interp):
    puzzle = make_puzzle(interp, 2, 11)
    first = puzzle["program"][0]
    # Repeating an idempotent step would be removable; a program and its own copy of a no-op step must prune.
    no_op = next(a for a in range(interp.num_actions)
                 if all((r := interp.apply(g, interp.decode_index(a))) is not None and ds.same(r, g)
                        for g in puzzle["inputs"]))
    longer = [first, no_op] + puzzle["program"][1:]
    assert ds.reproduces(interp, longer, puzzle["inputs"], puzzle["outputs"])
    assert ds.pruned_length(interp, longer, puzzle["inputs"], puzzle["outputs"]) <= 2


def test_shortest_program_is_exact_on_small_cases(interp):
    one = make_puzzle(interp, 1, 21)
    assert ds.shortest_program(interp, one["inputs"], one["outputs"], max_length=2)[0] == 1
    two = make_puzzle(interp, 2, 22)
    found, counts = ds.shortest_program(interp, two["inputs"], two["outputs"], max_length=2)
    assert found in (1, 2)
    # If no single action does it, the answer must be 2 (the hidden program has two actions).
    single = any(ds.reproduces(interp, [a], two["inputs"], two["outputs"]) for a in range(interp.num_actions))
    assert found == (1 if single else 2)
    # Unreachable targets: an output of another shape cannot be made, since no action changes a grid's shape.
    odd = [np.zeros((g.shape[0] + 1, g.shape[1]), dtype=np.int8) for g in two["inputs"]]
    found, counts = ds.shortest_program(interp, two["inputs"], odd, max_length=2)
    assert found == 0 and len(counts) == 1 and counts[0] > 0


def test_useful_children_counts_add_up(interp):
    counts = ds.useful_children(interp, random_starts(5)[:3])
    assert counts["raises"] + counts["no_op"] + counts["one_colour"] + counts["useful_actions"] == interp.num_actions
    assert 0 < counts["distinct_useful"] <= counts["useful_actions"]


def test_child_value_is_the_sum_of_step_outcomes(interp):
    ds.arc3_path()
    from reward import step_outcome
    puzzle = make_puzzle(interp, 3, 31)
    parent = puzzle["inputs"]
    child = [interp.apply(g, interp.decode_index(puzzle["program"][0])) for g in parent]
    want = sum(step_outcome(p, c, o)[0] for p, c, o in zip(parent, child, puzzle["outputs"]))
    assert tree.child_value(step_outcome, parent, child, puzzle["outputs"]) == want


def search(puzzle, expand_kind, worker, **kw):
    pool = tree.Pool(1)
    pool.set_outputs(puzzle["outputs"])
    if expand_kind == "environment":
        expand = tree.environment_expander(pool)
    else:
        expand = tree.ordered_expander(pool, tree.random_order(puzzle["seed"], worker.interp.num_actions), kw.pop("count"))
    test = lambda program: worker.test_passes(program, puzzle["test_input"], puzzle["test_output"])  # noqa: E731
    return tree.best_first(puzzle, expand, test, **kw)


def test_environment_arm_finds_a_two_step_program(interp):
    worker = tree.NodeWorker()
    puzzle = make_puzzle(interp, 2, 41)
    result = search(puzzle, "environment", worker, seconds=120, batch=4)
    assert result.found and result.stopped == "found"
    assert len(result.program) <= 2
    assert ds.reproduces(interp, result.program, puzzle["inputs"], puzzle["outputs"])
    at = result.at_found
    assert at["interpreter_runs"] == at["nodes_expanded"] * interp.num_actions * 3
    assert at["network_passes"] == 0 and at["seconds"] > 0
    assert result.solved == worker.test_passes(result.program, puzzle["test_input"], puzzle["test_output"])


def test_children_are_distinct_useful_and_match_the_interpreter(interp):
    worker = tree.NodeWorker()
    puzzle = make_puzzle(interp, 2, 51)
    worker.set_outputs(puzzle["outputs"])
    children, runs = worker.children_all(ds.key_of(puzzle["inputs"]))
    assert runs == interp.num_actions * 3
    keys = [k for _, k, _ in children]
    assert len(set(keys)) == len(keys) == ds.useful_children(interp, puzzle["inputs"])["distinct_useful"]
    for action, key, _ in children[:50]:
        want = [interp.apply(g, interp.decode_index(action)) for g in puzzle["inputs"]]
        assert key == ds.key_of(want)
    # The ordered expansion with the full order and no limit gives the same set of children.
    ordered, _ = worker.children_ordered(ds.key_of(puzzle["inputs"]), range(interp.num_actions), 10 ** 6)
    assert {k for _, k, _ in ordered} == set(keys)
    # The same first action for each child, and the same value as summing step_outcome directly.
    assert [(a, k) for a, k, _ in ordered] == [(a, k) for a, k, _ in children]
    ds.arc3_path()
    from reward import step_outcome
    for (action, key, value), (_, _, other) in zip(children, ordered):
        child = tree.decode(key)
        assert value == other == tree.child_value(step_outcome, puzzle["inputs"], child, puzzle["outputs"])


def test_floor_is_deterministic_and_limited(interp):
    worker = tree.NodeWorker()
    puzzle = make_puzzle(interp, 3, 61)
    first = search(puzzle, "floor", worker, seconds=30, max_nodes=20, batch=4, count=8)
    second = search(puzzle, "floor", worker, seconds=30, max_nodes=20, batch=4, count=8)
    assert first.program == second.program and first.final["nodes_expanded"] == second.final["nodes_expanded"]
    assert first.final["children"] <= 8 * first.final["nodes_expanded"]


def test_merging_keeps_the_better_path():
    """A state reached twice before expansion keeps the higher value; a closed state is not reopened."""
    calls = []
    root = [np.array([[0, 1]], dtype=np.int8)]
    keys = {name: ds.key_of([np.array([v], dtype=np.int8)]) for name, v in
            {"x": [1, 2], "y": [2, 1], "m": [3, 4], "goal": [5, 6]}.items()}
    graph = {ds.key_of(root): [(0, keys["x"], 5.0), (1, keys["y"], 1.0)],
             keys["x"]: [(2, keys["m"], -5.0)],
             keys["y"]: [(3, keys["m"], 10.0)],
             keys["m"]: [(4, keys["goal"], 0.0)]}

    def expand(popped, costs):
        calls.append(list(popped))
        return [graph.get(k, []) for k in popped]

    puzzle = {"inputs": root, "outputs": tree.decode(keys["goal"])}
    result = tree.best_first(puzzle, expand, lambda program: True, seconds=10, batch=1)
    assert result.found
    # x (5) is expanded first and reaches m with 0; y (1) is next and reaches m with 11, which replaces the first
    # path before m is expanded. m is expanded once.
    assert result.program == [1, 3, 4]
    assert sum(k == keys["m"] for popped in calls for k in popped) == 1


# ---- the audit (scripts/puzzles/audit_depth_suite.py) can fail ------------------------------------------------------- #
def audit_module():
    import importlib.util
    import pathlib
    if not pathlib.Path(ARC_DIR).exists():
        pytest.skip("needs the official ARC-1 files")
    spec = importlib.util.spec_from_file_location("audit_depth_suite", "scripts/puzzles/audit_depth_suite.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.setup(ARC_DIR)
    return module


def stored(puzzle, depth):
    return {"id": "t", "source": "random", "split": "val", "task": None, "depth": depth, "program": list(puzzle["program"]),
            "inputs": [g.tolist() for g in puzzle["inputs"]], "outputs": [g.tolist() for g in puzzle["outputs"]],
            "test_input": puzzle["test_input"].tolist(), "test_output": puzzle["test_output"].tolist()}


def test_the_audit_catches_a_wrong_program_and_a_short_puzzle(interp):
    audit = audit_module()
    puzzle = make_puzzle(interp, 2, 71)
    good = audit.audit((stored(puzzle, 2), False))
    assert good["replay"] and good["length"] and good["starts_distinct"] and good["no_one_colour"] and good["shapes"]
    assert good["within_two"] in (1, 2)                       # a two-step puzzle is short, and the audit says so
    broken = stored(puzzle, 2)
    broken["program"] = [broken["program"][1], broken["program"][0]] if broken["program"][0] != broken["program"][1] else [0, 0]
    assert not audit.audit((broken, False))["replay"] or broken["program"] == list(puzzle["program"])
    wrong_length = stored(puzzle, 3)
    assert not audit.audit((wrong_length, False))["length"]


def test_the_independent_within_three_agrees_on_small_grids(interp):
    audit = audit_module()
    rng = np.random.default_rng(81)
    starts = [rng.integers(0, 2, size=(2, 3)).astype(np.int8) for _ in range(4)]
    starts = [s if not ds.one_colour(s) else np.array([[0, 1, 0], [1, 0, 1]], np.int8) for s in starts]
    drawn = ds.draw_program(interp, starts, 3, np.random.default_rng(81))
    if drawn is None:
        pytest.skip("no three-step program on these grids")
    program, states = drawn
    found, _ = audit.within_three(interp, starts[:3], states[-1][:3])
    assert found                                              # the hidden program itself has three actions
    shortest, _ = ds.shortest_program(interp, starts[:3], states[-1][:3], max_length=3)
    assert 1 <= shortest <= 3
    odd = [np.zeros((3, 3), np.int8) + 1 for _ in range(3)]  # another shape: never reachable
    assert audit.within_three(interp, starts[:3], odd)[0] is False
    assert ds.shortest_program(interp, starts[:3], odd, max_length=3)[0] == 0
