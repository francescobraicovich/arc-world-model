"""Beam search over programs whose candidate actions come from gradient proposals through the world model.

At every depth each beam entry (the grids of the k examples after the program so far) gets its own
list of `count` real actions, and only those are run in the interpreter; the children are scored by
wrong cells against the puzzle's FINAL outputs, as in `methods.beam_search`, which does the rest
(width, de-duplication, verifying programs in the interpreter, the only place a program is accepted).

Three ways to choose an entry's candidates, all against the final outputs:

  proposal_beam            gradient descent in the action latent (proposals.py): the batched run of every
                           entry at once, `restarts` starts each, the end points snapped to real actions,
                           the restarts merged, the first `count` distinct actions kept;
  proposal_beam_rescored   the same, but the first `rescore` merged actions are re-ordered by the loss of the
                           network's prediction for each as a hard action before the first `count` are kept;
  network_ranked_beam      no gradient: all 2,484 actions run as hard actions through the network, the
                           `count` with the smallest loss kept. It isolates what the gradient adds over
                           enumerating the network. It is a baseline for the gradient, not the project's method.

Cost. Interpreter runs are counted by `methods.Counter`: `count` actions on each of the k grids per entry.
Network passes are counted as in proposals.py (a forward over one grid is 1, a gradient step 3, a re-scored
or enumerated candidate 1 per grid). Seconds: `network_seconds` is the time in candidate generation (GPU),
the rest of a puzzle's seconds is the interpreter and the bookkeeping on the CPU.
"""
import time

import torch

from src.dreamer.search.interpreter import NUM_ACTIONS
from src.dreamer.search.methods import Counter, beam_search, children_of
from src.dreamer.search.proposals import (Settings, gradient_passes, interleave, is_variational, objective_loss,
                                          rank_actions, score_actions, start_points, synchronise)
from src.dreamer.search.relax import latent_predict

METHODS = ("proposal_beam", "proposal_beam_rescored", "network_ranked_beam")
RESCORED = 400


def beam_settings(model, rescore=0):
    """The tuned settings of the one-step experiment; snapping suits the kind of network."""
    return Settings(start="diverse", objective="cross_entropy", snapping="gaussian" if is_variational(model) else "euclidean",
                    steps=150, restarts=16, rescore=rescore)


def search_entries(model, states, targets, settings, generator):
    """Gradient descent for every beam entry at once: `restarts` starts each, all in one batch.

    `states` is (E, k, 10, 10), `targets` the puzzle's (k, 10, 10) final outputs. Adam works on each
    latent separately, so an entry's runs do not depend on the other entries in the batch. Returns the
    end points, three (E * restarts, d) with entry-major rows, and each run's loss (E, restarts).
    """
    device = model.device
    entries, examples = states.shape[:2]
    runs = entries * settings.restarts
    flat_states = states.repeat_interleave(settings.restarts, 0).reshape(-1, 10, 10).to(device)
    flat_targets = targets.repeat(runs, 1, 1).to(device)
    theta = [t.requires_grad_(True) for t in start_points(model, settings.start, runs, generator)]
    optimiser = torch.optim.Adam(theta, lr=settings.learning_rate)
    for _ in range(settings.steps):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = latent_predict(model, flat_states, [t.repeat_interleave(examples, 0) for t in theta])
        loss = objective_loss(logits, flat_targets, settings.objective, examples)
        optimiser.zero_grad()
        loss.sum().backward()
        optimiser.step()
    return [t.detach() for t in theta], loss.detach().float().view(entries, settings.restarts)


def proposed_candidates(model, states, targets, settings, count, generator):
    """For each of the E entries `count` distinct real actions from gradient proposals, and the network passes used."""
    entries, examples = states.shape[:2]
    device = model.device
    states, targets = states.to(device), targets.to(device)
    theta, losses = search_entries(model, states, targets, settings, generator)
    pool = max(count, settings.rescore)
    best_first = losses.argsort(dim=1, stable=True) + settings.restarts * torch.arange(entries, device=losses.device)[:, None]
    ranked = rank_actions(model, [z[best_first.reshape(-1)] for z in theta], settings.snapping)[:, :pool].cpu()
    ranked = ranked.view(entries, settings.restarts, pool)
    lists = []
    for i in range(entries):
        actions = interleave(ranked[i], pool)
        if settings.rescore:
            order = score_actions(model, states[i], targets, torch.tensor(actions), settings.objective).argsort(stable=True)
            actions = [actions[j] for j in order.tolist()]
        lists.append(actions[:count])
    return lists, entries * (gradient_passes(settings, examples) + settings.rescore * examples)


def network_ranked_candidates(model, states, targets, count):
    """For each of the E entries the `count` actions whose hard prediction by the network has the smallest loss to the targets."""
    entries, examples = states.shape[:2]
    device = model.device
    states, targets = states.to(device), targets.to(device)
    everything = torch.arange(NUM_ACTIONS)
    lists = [score_actions(model, states[i], targets, everything, "cross_entropy").argsort(stable=True)[:count].tolist()
             for i in range(entries)]
    return lists, entries * examples * NUM_ACTIONS


class Proposer:
    """The `expand` function of `beam_search` for one puzzle: candidates from `choose(states)`, children from the interpreter.

    `choose` takes the (E, k, 10, 10) grids of the beam and returns (one action list per entry, network passes).
    The network passes and the seconds spent in `choose` accumulate here.
    """

    def __init__(self, run, choose, device):
        self.run, self.choose, self.device = run, choose, device
        self.passes, self.network_seconds = 0, 0.0

    def __call__(self, states):
        synchronise(self.device)
        began = time.perf_counter()
        lists, passes = self.choose(states)
        synchronise(self.device)
        self.network_seconds += time.perf_counter() - began
        self.passes += passes
        return children_of(self.run, states, lists), passes


def chooser(model, method, targets, count, generator):
    """`choose` of a method in METHODS for a puzzle with final outputs `targets`."""
    if method == "network_ranked_beam":
        return lambda states: network_ranked_candidates(model, states, targets, count)
    settings = beam_settings(model, RESCORED if method == "proposal_beam_rescored" else 0)
    return lambda states: proposed_candidates(model, states, targets, settings, count, generator)


def beam_with_candidates(puzzle, run, choose, device, max_depth, beam=8):
    """`beam_search` with candidates from `choose`; the result gains network_passes, network_seconds, interpreter_seconds."""
    counted = Counter(run)
    expander = Proposer(counted, choose, device)
    result = beam_search(puzzle, counted, expander, max_depth, beam, verify_top=beam)
    assert result["simulated"] == expander.passes
    return {**result, "network_passes": expander.passes, "network_seconds": expander.network_seconds,
            "interpreter_seconds": result["seconds"] - expander.network_seconds}


def proposal_beam_search(puzzle, run, model, method, max_depth, beam=8, count=64, seed=0):
    """Run one of METHODS on a puzzle; `seed` fixes the starting points of the gradient runs."""
    choose = chooser(model, method, puzzle["outputs"], count, torch.Generator().manual_seed(seed))
    return beam_with_candidates(puzzle, run, choose, model.device, max_depth, beam)
