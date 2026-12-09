"""Ways to find the hidden program of a puzzle, each reporting what it cost.

Cost is counted in *interpreter runs* (one action on one grid) and in wall-clock seconds, so a
method that replaces interpreter runs with network evaluations has to win on the clock, not only
on the counter. Every method returns {"solved", "found", "program", "runs", "seconds"}: `found`
means the program reproduces every example pair, `solved` that it also gets the test right.
"""
import time

import torch

from src.dreamer.data.metadata import grid_metadata
from src.dreamer.search.interpreter import ACTIONS, NUM_ACTIONS, action_index
from src.dreamer.search.puzzles import apply, run_program


class Counter:
    def __init__(self, run):
        self.run, self.runs = run, 0

    def __call__(self, action, grid):
        self.runs += 1
        return self.run(action, grid)


def mismatch(grids, targets):
    """Cells that differ, summed over the examples; grids and targets are (k, 10, 10)."""
    return int((grids != targets).sum())


def verify(run, program, puzzle):
    """Does `program` reproduce every example, and the test? Costs len(program) runs per grid."""
    for grid_in, grid_out in zip(puzzle["inputs"], puzzle["outputs"]):
        out = run_program(run, program, grid_in)
        if out is None or not torch.equal(out, grid_out):
            return False, False
    out = run_program(run, program, puzzle["test_input"])
    return True, out is not None and torch.equal(out, puzzle["test_output"])


def finish(run, puzzle, program, started):
    found, solved = verify(run, program, puzzle) if program is not None else (False, False)
    return {"solved": bool(solved), "found": bool(found), "program": program,
            "found_length": len(program) if found else None,
            "runs": run.runs, "seconds": time.time() - started}


def breadth_first(puzzle, run, max_depth, budget):
    """Every program up to max_depth, states deduplicated, stopped at `budget` interpreter runs."""
    run, started = Counter(run), time.time()
    targets = puzzle["outputs"]
    frontier = {tuple(puzzle["inputs"].flatten().tolist()): ([], puzzle["inputs"])}
    for _ in range(max_depth):
        nxt = {}
        for program, grids in frontier.values():
            for action in range(NUM_ACTIONS):
                if run.runs >= budget:
                    return finish(run, puzzle, None, started)
                outs = [apply(run, action, g) for g in grids]
                if any(o is None for o in outs):
                    continue
                state = torch.stack(outs)
                if torch.equal(state, targets):
                    return finish(run, puzzle, program + [action], started)
                nxt.setdefault(tuple(state.flatten().tolist()), (program + [action], state))
        frontier = nxt
    return finish(run, puzzle, None, started)


def best_first(puzzle, run, max_depth, budget):
    """Expand the state closest to the targets (fewest wrong cells), states deduplicated."""
    run, started = Counter(run), time.time()
    targets = puzzle["outputs"]
    start = puzzle["inputs"]
    seen = {tuple(start.flatten().tolist())}
    frontier = [(mismatch(start, targets), [], start)]
    while frontier and run.runs < budget:
        frontier.sort(key=lambda item: item[0])
        _, program, grids = frontier.pop(0)
        if len(program) >= max_depth:
            continue
        for action in range(NUM_ACTIONS):
            if run.runs >= budget:
                break
            outs = [apply(run, action, g) for g in grids]
            if any(o is None for o in outs):
                continue
            state = torch.stack(outs)
            if torch.equal(state, targets):
                return finish(run, puzzle, program + [action], started)
            key = tuple(state.flatten().tolist())
            if key not in seen:
                seen.add(key)
                frontier.append((mismatch(state, targets), program + [action], state))
    return finish(run, puzzle, None, started)


@torch.no_grad()
def predict_children(model, states, chunk=4096):
    """The network's next grid for every (state, action): (len(states), NUM_ACTIONS, 10, 10)."""
    device = model.device
    n = len(states)
    flat = states.unsqueeze(1).expand(n, NUM_ACTIONS, 10, 10).reshape(-1, 10, 10)
    acts = ACTIONS.repeat(n, 1)
    out = torch.empty_like(flat)
    for start in range(0, len(flat), chunk):
        state = flat[start:start + chunk].to(device)
        batch = {"state": state, "action_colour": acts[start:start + chunk, 0].to(device),
                 "action_selection": acts[start:start + chunk, 1].to(device),
                 "action_transform": acts[start:start + chunk, 2].to(device), **grid_metadata(state)}
        out[start:start + chunk] = model.predict_grid(batch).view(-1, 10, 10).cpu()
    return out.view(n, NUM_ACTIONS, 10, 10)


SENTINEL = -5  # a child grid that was never simulated; it mismatches every cell


def expand_with_network(model):
    """Every action's child grid, predicted by the network: (E, k, A, 10, 10), and the grids simulated."""
    def expand(states):
        e, k = states.shape[:2]
        kids = predict_children(model, states.reshape(-1, 10, 10)).view(e, k, NUM_ACTIONS, 10, 10)
        return kids, e * k * NUM_ACTIONS
    return expand


def expand_with_interpreter(run):
    """The same, computed exactly by the interpreter (counted in `run`). Invalid results are never chosen."""
    def expand(states):
        e, k = states.shape[:2]
        kids = torch.full((e, k, NUM_ACTIONS, 10, 10), SENTINEL, dtype=torch.long)
        for i in range(e):
            for j in range(k):
                for action in range(NUM_ACTIONS):
                    out = apply(run, action, states[i, j])
                    if out is not None:
                        kids[i, j, action] = out
        return kids, 0
    return expand


def beam_search(puzzle, run, expand, max_depth, beam=8, verify_top=8):
    # `run` is a Counter shared with `expand`, so interpreter runs spent expanding are counted
    """Beam search over programs. `expand` supplies the children of each beam entry.

    Each beam entry is a program with the grids it leads to for the k examples. Children are scored
    by wrong cells against the targets, deduplicated, and the best `beam` are kept; the best
    `verify_top` at each depth are replayed in the interpreter, the only place a program is accepted.
    `expand` returns the (E, k, A, 10, 10) children and how many grids it simulated.
    """
    started = time.time()
    targets = puzzle["outputs"]
    k = len(targets)
    entries = [([], puzzle["inputs"])]
    checked, simulated = set(), 0
    for _ in range(max_depth):
        kids, cost = expand(torch.stack([g for _, g in entries]))
        simulated += cost
        wrong = (kids != targets.view(1, k, 1, 10, 10)).sum((1, 3, 4))          # (E, A)
        order = torch.argsort(wrong.flatten())
        picked, seen = [], set()
        for flat in order.tolist():
            e, a = divmod(flat, NUM_ACTIONS)
            state = kids[e, :, a]
            key = tuple(state.flatten().tolist())
            if key in seen or int(wrong[e, a]) >= 100 * k:
                continue
            seen.add(key)
            picked.append((entries[e][0] + [a], state))
            if len(picked) == max(beam, verify_top):
                break
        for program, _ in picked[:verify_top]:
            if tuple(program) in checked:
                continue
            checked.add(tuple(program))
            found, solved = verify(run, program, puzzle)
            if found:
                return {"solved": bool(solved), "found": True, "program": program, "found_length": len(program),
                        "runs": run.runs, "simulated": simulated, "seconds": time.time() - started}
        entries = picked[:beam]
        if not entries:
            break
    return {"solved": False, "found": False, "program": None, "found_length": None, "runs": run.runs,
            "simulated": simulated, "seconds": time.time() - started}


def model_beam(puzzle, run, model, max_depth, beam=8, verify_top=8):
    """Beam search whose expansions are the network's predictions of every action's result."""
    return beam_search(puzzle, Counter(run), expand_with_network(model), max_depth, beam, verify_top)


def interpreter_beam(puzzle, run, max_depth, beam=8, verify_top=8):
    """The same beam search with exact children: an upper bound for any network-simulated beam."""
    counted = Counter(run)
    return beam_search(puzzle, counted, expand_with_interpreter(counted), max_depth, beam, verify_top)


def children_of(run, states, candidate_sets):
    """Exact children of each entry for just its own candidate actions: (E, k, A, 10, 10)."""
    e, k = states.shape[:2]
    kids = torch.full((e, k, NUM_ACTIONS, 10, 10), SENTINEL, dtype=torch.long)
    for i, actions in enumerate(candidate_sets):
        for action in actions:
            for j in range(k):
                out = apply(run, action, states[i, j])
                if out is not None:
                    kids[i, j, action] = out
    return kids


def expand_with_random_actions(run, count=64, seed=0):
    """Control: `count` random real actions per entry, tried in the interpreter."""
    rng = torch.Generator().manual_seed(seed)

    def expand(states):
        sets = [torch.randperm(NUM_ACTIONS, generator=rng)[:count].tolist() for _ in range(len(states))]
        return children_of(run, states, sets), 0
    return expand


def expand_with_latent_proposals(run, model, targets, starts=8, neighbours=8, steps=150, lr=0.05, nearest=3):
    """Gradient search in the action latent proposes about starts x neighbours real actions per entry.

    From `starts` random points in the continuous space of the three action factors, each moved by
    gradient descent through the network to make its predicted next grids match the targets (the
    stand-in for predicted reward), take the `neighbours` real actions closest to the end point
    (nearest rows in each factor, best combinations by total distance). Those candidates, and only
    those, are tried in the interpreter. The gradient steps are counted as grid simulations.
    """
    from src.dreamer.search.relax import grid_ce, latent_predict, row_means

    rows = row_means(model)

    def expand(states):
        e, k = states.shape[:2]
        device = model.device
        flat = states.repeat_interleave(starts, 0).reshape(-1, 10, 10).to(device)      # (E*S*k, 10, 10)
        goal = targets.repeat(e * starts, 1, 1).to(device)
        centre = [m.mean(0, keepdim=True) for m in rows]
        theta = [(c + 0.1 * c.std() * torch.randn(e * starts, c.shape[-1], device=device)).requires_grad_(True) for c in centre]
        optimiser = torch.optim.Adam(theta, lr=lr)
        for _ in range(steps):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = latent_predict(model, flat, [t.repeat_interleave(k, 0) for t in theta])
            loss = grid_ce(logits, goal).view(e * starts, k).sum(1)
            optimiser.zero_grad()
            loss.sum().backward()
            optimiser.step()
        with torch.no_grad():
            near = [torch.cdist(t.detach().float(), m.float()).topk(min(nearest, m.shape[0]), largest=False) for t, m in zip(theta, rows)]
        sets = []
        for i in range(e):
            wanted = {}
            for r in range(i * starts, (i + 1) * starts):
                scored = []
                for c, dc in zip(near[0].indices[r].tolist(), near[0].values[r].tolist()):
                    for s_, ds in zip(near[1].indices[r].tolist(), near[1].values[r].tolist()):
                        for t_, dt in zip(near[2].indices[r].tolist(), near[2].values[r].tolist()):
                            scored.append((dc + ds + dt, action_index(c, s_, t_)))
                for dist, action in sorted(scored)[:neighbours]:
                    wanted[action] = min(dist, wanted.get(action, dist))
            sets.append(sorted(wanted))
        return children_of(run, states, sets), 3 * steps * e * starts * k
    return expand


def latent_beam(puzzle, run, model, max_depth, beam=8, verify_top=8):
    """Beam search that tries only the real actions nearest to gradient-optimised latent points."""
    for module in model.stage.modules.values():
        module.requires_grad_(False)
    counted = Counter(run)
    return beam_search(puzzle, counted, expand_with_latent_proposals(counted, model, puzzle["outputs"]), max_depth, beam, verify_top)


def random_beam(puzzle, run, max_depth, beam=8, verify_top=8, count=64):
    """The same beam search over 64 random real actions per entry: what the proposals must beat."""
    counted = Counter(run)
    return beam_search(puzzle, counted, expand_with_random_actions(counted, count), max_depth, beam, verify_top)
