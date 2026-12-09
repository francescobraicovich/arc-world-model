"""Multi-step puzzles: a few example pairs made by one hidden program, plus a held-out test input."""
import numpy as np
import torch

from src.dreamer.search.interpreter import ACTIONS, NUM_ACTIONS, pad10

BUFFER = "data/rb_mixed20000010_default.pt"
PUZZLE_FILE = "data/puzzles.pt"
EXAMPLES = 3  # training pairs per puzzle; one more grid is the held-out test


def apply(run, action, grid):
    """One interpreter step on a padded 10 x 10 grid: the padded result, or None if it fails."""
    out = run(ACTIONS[action], grid.numpy())
    if out is None or out.ndim != 2 or out.size == 0 or max(out.shape) > 10:
        return None
    return pad10(out)


def run_program(run, program, grid):
    for action in program:
        grid = apply(run, action, grid)
        if grid is None:
            return None
    return grid


def make_puzzles(states, depth, count, seed, run, examples=EXAMPLES, tries=60, keep=None):
    """Sample hidden programs of `depth` actions, each step chosen among actions that change every grid.

    Picking steps one at a time (rather than rejecting whole random programs) keeps deep puzzles
    available: most random actions are no-ops on a given grid. A step is also refused if it returns
    every grid to a state it was in earlier, which would make the program shorter than it looks.
    `states` is (N, 10, 10), the padded grids examples start from. Each puzzle is a dict with the
    program and `inputs`, `outputs` (examples, 10, 10) and `test_input`, `test_output`.
    `keep(puzzle)`, if given, must return True for a puzzle to be accepted.
    """
    rng = np.random.default_rng(seed)
    puzzles, attempts = [], 0
    while len(puzzles) < count and attempts < 50 * count:
        attempts += 1
        starts = [states[i].long().clone() for i in rng.integers(len(states), size=examples + 1)]
        grids, program, history = starts, [], [tuple(g.flatten().tolist() for g in starts)]
        for _ in range(depth):
            for action in rng.permutation(NUM_ACTIONS)[:tries].tolist():
                nxt = [apply(run, action, g) for g in grids]
                if any(n is None for n in nxt) or any(torch.equal(n, g) for n, g in zip(nxt, grids)):
                    continue
                key = tuple(g.flatten().tolist() for g in nxt)
                if key in history:
                    continue
                history.append(key)
                grids, program = nxt, program + [action]
                break
            else:
                break
        if len(program) == depth:
            puzzle = {"program": program, "inputs": torch.stack(starts[:examples]),
                            "outputs": torch.stack(grids[:examples]),
                            "test_input": starts[examples], "test_output": grids[examples]}
            if keep is None or keep(puzzle):
                puzzles.append(puzzle)
    return puzzles


def shortest_within_two(puzzle, run, max_len=2):
    """The length (1 or 2) of the shortest program of at most `max_len` actions that reproduces every example, else 0.

    Exhaustive and exact. The second action is searched once per distinct first-example grid after
    the first action, and every first action that leads to that grid is then checked against the
    other examples, so two first actions that agree on one example but differ on another are both tried.
    """
    first_in, first_out = puzzle["inputs"][0], puzzle["outputs"][0]

    def fits_rest(program):
        for grid, want in zip(puzzle["inputs"][1:], puzzle["outputs"][1:]):
            out = run_program(run, program, grid)
            if out is None or not torch.equal(out, want):
                return False
        return True

    by_state = {}
    for action in range(NUM_ACTIONS):
        out = apply(run, action, first_in)
        if out is None:
            continue
        if torch.equal(out, first_out) and fits_rest([action]):
            return 1
        by_state.setdefault(tuple(out.flatten().tolist()), (out, []))[1].append(action)
    if max_len < 2:
        return 0
    for state, firsts in by_state.values():
        for action in range(NUM_ACTIONS):
            nxt = apply(run, action, state)
            if nxt is not None and torch.equal(nxt, first_out):
                if any(fits_rest([first, action]) for first in firsts):
                    return 2
    return 0


def start_grids(buffer=BUFFER, seed=0, val_fraction=0.1):
    """Padded grids from the validation episodes of the buffer's seed-0 split."""
    from src.dreamer.data import ReplayBufferDataset, split_dataset
    dataset = ReplayBufferDataset(buffer)
    _, val, _ = split_dataset(dataset, buffer, seed, val_fraction, "splits")
    return dataset.data["state"][torch.tensor(val.indices)].long()


# How arc3's buffer generator draws the first grid of an episode (buffer/factorized_buffer_config.yaml:
# random_grid_h_lambda, random_grid_w_lambda, random_num_colors); the 1M buffer's episode starts match these.
GRID_ROW_LAMBDA, GRID_COLUMN_LAMBDA, GRID_MAX_COLOURS = 5, 5, 4


def fresh_grids(count, seed, arc3="arc3"):
    """`count` newly drawn random grids, padded: (count, 10, 10). Same sampler and parameters as the training buffers."""
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(arc3).resolve()))
    from buffer.generation_core import sample_random_grid
    rng = np.random.default_rng(seed)
    return torch.stack([pad10(sample_random_grid(rng, GRID_ROW_LAMBDA, GRID_COLUMN_LAMBDA, GRID_MAX_COLOURS))
                        for _ in range(count)])


def colour_count(grid):
    """Distinct colours in a padded grid, not counting the -1 padding."""
    return len(torch.unique(grid[grid >= 0]))


def make_irreducible_candidate(pool, depth, seed, run, examples=5, tries=60, attempts=50):
    """One hidden program of `depth` actions on fresh start grids, or None if no attempt built one.

    Starts are `examples` + 1 distinct grids of the padded `pool`, each with at least two colours. Each step
    is chosen among random actions so that it changes every grid, leaves none a single colour (as arc3's
    generate_ideal_action_plan does), and does not return every grid to a state it was in before.
    The puzzle has the same fields as make_puzzles.
    """
    rng = np.random.default_rng(seed)
    usable = [i for i in range(len(pool)) if colour_count(pool[i]) >= 2]
    for _ in range(attempts):
        if len(usable) < examples + 1:
            return None
        starts = [pool[i].long().clone() for i in rng.choice(usable, size=examples + 1, replace=False)]
        if len({g.numpy().tobytes() for g in starts}) < len(starts):
            continue
        grids, program, history = starts, [], [tuple(g.flatten().tolist() for g in starts)]
        for _ in range(depth):
            for action in rng.permutation(NUM_ACTIONS)[:tries].tolist():
                nxt = [apply(run, action, g) for g in grids]
                if any(n is None for n in nxt) or any(torch.equal(n, g) for n, g in zip(nxt, grids)):
                    continue
                if any(colour_count(n) < 2 for n in nxt):
                    continue
                key = tuple(g.flatten().tolist() for g in nxt)
                if key in history:
                    continue
                history.append(key)
                grids, program = nxt, program + [action]
                break
            else:
                break
        if len(program) == depth:
            return {"program": program, "inputs": torch.stack(starts[:examples]), "outputs": torch.stack(grids[:examples]),
                    "test_input": starts[examples], "test_output": grids[examples]}
    return None


def truncated(puzzle, examples):
    """The same puzzle showing only its first `examples` pairs."""
    return {**puzzle, "inputs": puzzle["inputs"][:examples], "outputs": puzzle["outputs"][:examples]}


def every_step_needed(puzzle, run):
    """True if deleting any one step of the hidden program stops it reproducing every example pair."""
    program = puzzle["program"]
    for skipped in range(len(program)):
        shorter = program[:skipped] + program[skipped + 1:]
        if all((out := run_program(run, shorter, grid)) is not None and torch.equal(out, want)
               for grid, want in zip(puzzle["inputs"], puzzle["outputs"])):
            return False
    return True
