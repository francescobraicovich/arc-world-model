"""Proposing real actions by gradient descent through a trained world model, and scoring the proposals.

For a one-step task (a few input -> output grid pairs made by one hidden action), `propose_actions`

1. draws starting points in the latent space of the three action factors (colour function,
   selection function, transform): the vectors `stage.embed_action` returns, so the embedding
   rows of a plain network and the Gaussian means `mu_head(row)` of a variational one;
2. moves them by gradient descent through the network to make its predicted next grids match
   the examples (`cross_entropy`, or `matched_cells`: minus the expected number of correct cells);
3. snaps every end point to real actions by ranking all 2,484 of them (summed distance to the
   rows of the three factors, or for variational networks the summed log-density of the end
   point under each row's Gaussian), and merges the restarts into one ordered list;
4. optionally re-scores the head of that list by running each candidate as a hard action
   through the network, and orders it by that loss.

The quality of a list is its recall@K: the share of tasks whose first K actions contain one that
reproduces every example. `chance_recall` is the exact value for K random distinct actions.

Passes. A pass is one network forward over one grid. A gradient step costs 3 passes per grid
(a forward and a backward that is counted as two forwards), a re-scored candidate costs 1.
"""
import math
import time
from dataclasses import dataclass, fields

import numpy as np
import torch

from src.dreamer.data.metadata import grid_metadata
from src.dreamer.search.interpreter import ACTIONS, NUM_ACTIONS
from src.dreamer.search.relax import grid_ce, latent_predict, row_means

LIST_LENGTH = 100        # real actions handed to the interpreter per task
FORWARD_EQUIVALENTS_PER_STEP = 3
STARTS = ("centroid", "diverse")
OBJECTIVES = ("cross_entropy", "matched_cells")
SNAPPINGS = ("euclidean", "gaussian")
EMBEDDERS = ("colour_embedder", "selection_embedder", "transform_embedder")


@dataclass(frozen=True)
class Settings:
    start: str = "diverse"
    objective: str = "cross_entropy"
    snapping: str = "euclidean"
    steps: int = 150
    restarts: int = 8
    rescore: int = 0            # candidates re-scored by the network (the head of the list); 0 = off
    learning_rate: float = 0.05

    def __post_init__(self):
        assert self.start in STARTS and self.objective in OBJECTIVES and self.snapping in SNAPPINGS
        assert self.rescore == 0 or self.rescore >= LIST_LENGTH

    @property
    def name(self):
        return (f"{self.start}/{self.objective}/{self.snapping}/steps{self.steps}"
                f"/restarts{self.restarts}/rescore{self.rescore}")

    @classmethod
    def parse(cls, text):
        """From 'start=diverse,steps=30,...'; unspecified fields keep their defaults."""
        kinds = {field.name: field.type for field in fields(cls)}
        pairs = dict(item.split("=") for item in text.split(",") if item)
        return cls(**{key: kinds[key](value) for key, value in pairs.items()})


def is_variational(model):
    return hasattr(model.stage.modules[EMBEDDERS[0]], "mu_head")


def freeze(model):
    for module in model.stage.modules.values():
        module.requires_grad_(False)


def row_log_variances(model):
    """Log-variance of each real action row's Gaussian, per factor (variational networks only)."""
    out = []
    for name in EMBEDDERS:
        embedder = model.stage.modules[name]
        with torch.no_grad():
            out.append(embedder.logvar_head(embedder.weight))
    return out


def start_points(model, start, restarts, generator):
    """Three (restarts, dim) latents on the model's device. Noise is drawn on the CPU from `generator`."""
    device = model.device
    out = []
    for rows in row_means(model):
        noise = torch.randn(restarts, rows.shape[1], generator=generator).to(device)
        if start == "centroid":
            centre = rows.mean(0, keepdim=True)
            point = centre + 0.1 * centre.std() * noise
        elif is_variational(model):
            point = noise                                           # a sample of the prior N(0, I)
        else:
            # A random real row plus noise whose norm is about the median nearest-neighbour distance.
            distances = torch.cdist(rows, rows)
            distances.fill_diagonal_(float("inf"))
            spread = distances.min(1).values.median() / math.sqrt(rows.shape[1])
            chosen = torch.randint(len(rows), (restarts,), generator=generator).to(device)
            point = rows[chosen] + spread * noise
        out.append(point)
    return out


def objective_loss(logits, targets, objective, examples):
    """One loss per restart from (restarts * examples, 10, 10, 12) logits; examples are the minor index."""
    if objective == "cross_entropy":
        per_row = grid_ce(logits, targets)
    else:
        probabilities = logits[..., 1:].float().softmax(-1)
        colour = targets.clamp(min=0).unsqueeze(-1)
        matched = probabilities.gather(-1, colour).squeeze(-1) * (targets >= 0)
        per_row = -matched.sum((1, 2))
    return per_row.view(-1, examples).sum(1)


def synchronise(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def search_latents(model, states, targets, start, objective, restarts, snapshots, learning_rate, generator):
    """Gradient descent from `restarts` starting points; the end points after each step in `snapshots`.

    `states` and `targets` are the (examples, 10, 10) grids of the task. The Adam updates do not
    depend on how many steps will follow, so one run of max(snapshots) steps gives the end points of
    every shorter run. Returns {step: {"latents": 3 x (restarts, dim), "losses": (restarts,),
    "seconds": float}}, the loss being that of the last step taken, before its update.
    """
    device = model.device
    examples = len(states)
    synchronise(device)
    began = time.perf_counter()
    theta = [t.requires_grad_(True) for t in start_points(model, start, restarts, generator)]
    optimiser = torch.optim.Adam(theta, lr=learning_rate)
    flat_states, flat_targets = states.repeat(restarts, 1, 1), targets.repeat(restarts, 1, 1)
    out = {}
    for step in range(1, max(snapshots) + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = latent_predict(model, flat_states, [t.repeat_interleave(examples, 0) for t in theta])
        loss = objective_loss(logits, flat_targets, objective, examples)
        optimiser.zero_grad()
        loss.sum().backward()
        optimiser.step()
        if step in snapshots:
            synchronise(device)
            out[step] = {"latents": [t.detach().clone() for t in theta], "losses": loss.detach().float().cpu(),
                         "seconds": time.perf_counter() - began}
    return out


def rank_actions(model, latents, snapping):
    """For every end point, all actions best first: (restarts, NUM_ACTIONS) action numbers.

    Numbers are (colour * NUM_S + selection) * NUM_T + transform, which is the flat index of a
    (NUM_C, NUM_S, NUM_T) array of per-factor scores added together.
    """
    rows = row_means(model)
    if snapping == "euclidean":
        scores = [-torch.cdist(z.float(), m.float()) for z, m in zip(latents, rows)]
    else:
        assert is_variational(model), "gaussian snapping needs the mean and variance heads of a variational network"
        scores = [-0.5 * (((z.float()[:, None] - m.float()[None]) ** 2) / v.exp()[None] + v[None]).sum(-1)
                  for z, m, v in zip(latents, rows, row_log_variances(model))]
    total = scores[0][:, :, None, None] + scores[1][:, None, :, None] + scores[2][:, None, None, :]
    return total.reshape(len(latents[0]), -1).argsort(dim=1, descending=True, stable=True)


def interleave(rankings, length):
    """Best candidate of every list, then every second candidate, and so on; repeats dropped."""
    merged = rankings.t().reshape(-1).tolist()
    return list(dict.fromkeys(merged))[:length]


@torch.no_grad()
def score_actions(model, states, targets, actions, objective, chunk=4096):
    """The objective's loss when each action in `actions` is run as a hard action: (len(actions),)."""
    examples = len(states)
    per_chunk = max(1, chunk // examples)
    out = []
    for first in range(0, len(actions), per_chunk):
        picked = ACTIONS[actions[first:first + per_chunk]].to(model.device)
        count = len(picked)
        state = states.repeat(count, 1, 1)
        acts = picked.repeat_interleave(examples, 0)
        batch = {"state": state, "action_colour": acts[:, 0], "action_selection": acts[:, 1],
                 "action_transform": acts[:, 2], **grid_metadata(state)}
        logits = model.stage.predict(batch)["next_state_logits"]
        out.append(objective_loss(logits, targets.repeat(count, 1, 1), objective, examples).float().cpu())
    return torch.cat(out)


def list_candidates(model, states, targets, found, settings):
    """The ordered list of real actions from end points `found` (one entry of `search_latents`)."""
    device = model.device
    synchronise(device)
    began = time.perf_counter()
    restarts = settings.restarts
    latents = [z[:restarts] for z in found["latents"]]
    best_first = found["losses"][:restarts].argsort(stable=True).to(device)
    pool = max(LIST_LENGTH, settings.rescore)
    rankings = rank_actions(model, [z[best_first] for z in latents], settings.snapping)[:, :pool].cpu()
    actions = interleave(rankings, pool)
    if settings.rescore:
        losses = score_actions(model, states, targets, torch.tensor(actions), settings.objective)
        actions = [actions[i] for i in losses.argsort(stable=True).tolist()]
    synchronise(device)
    return {"actions": actions[:LIST_LENGTH], "first_actions": rankings[:, 0].tolist(),
            "seconds": time.perf_counter() - began,
            "passes": len(states) * settings.rescore}


def gradient_passes(settings, examples):
    return FORWARD_EQUIVALENTS_PER_STEP * settings.steps * settings.restarts * examples


def propose_actions(model, states, targets, settings, generator):
    """One ordered list of LIST_LENGTH distinct real actions for the task (states -> targets).

    Returns the list, the seconds spent in the gradient phase and in snapping plus re-scoring,
    the network passes used, and the top-ranked action of each restart.
    """
    found = search_latents(model, states, targets, settings.start, settings.objective, settings.restarts,
                           (settings.steps,), settings.learning_rate, generator)[settings.steps]
    listed = list_candidates(model, states, targets, found, settings)
    return {"actions": listed["actions"], "first_actions": listed["first_actions"],
            "gradient_seconds": found["seconds"], "snap_seconds": listed["seconds"],
            "passes": gradient_passes(settings, len(states)) + listed["passes"]}


def fits(run, unpad, action, inputs, outputs):
    """Does `action` reproduce every training pair in the real interpreter?"""
    for grid_in, grid_out in zip(inputs, outputs):
        target = unpad(grid_out.numpy())
        out = run(ACTIONS[action], grid_in.numpy())
        if out is None or out.shape != target.shape or not np.array_equal(out, target):
            return False
    return True


def fitting_actions(run, unpad, inputs, outputs):
    """Every one of the 2,484 actions that reproduces every training pair."""
    return [a for a in range(NUM_ACTIONS) if fits(run, unpad, a, inputs, outputs)]


def chance_recall(fitting_counts, k, total=NUM_ACTIONS):
    """P(at least one of k random distinct actions fits), averaged over tasks with f fitting actions each."""
    return float(np.mean([1.0 - math.comb(total - f, k) / math.comb(total, k) for f in fitting_counts]))
