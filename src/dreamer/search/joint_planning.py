"""Joint planning: choose all K actions of a program at once by gradient descent through a rollout.

The latents of K actions (three vectors each: colour, selection, transform, the space
`stage.embed_action` returns) are optimised together so that the grid the world model predicts
after K steps matches each example's output. Each step's latent is then snapped to its nearest
real actions, and the candidate programs are verified in the real interpreter.

**The rollout.** The encoder reads integer grids, so a predicted grid cannot be fed back as it
is. Here a grid between steps is a (B, 10, 10, 12) tensor of class probabilities (class 0 is
padding, class c + 1 is colour c, as in the network's logits). The pieces of the network that read
the grid are handled without changing any module:

* the encoder's colour embedding is replaced for the call by the probability-weighted mix of its
  rows (`probabilities @ color_embed.weight`), which for a one-hot grid is exactly the lookup;
* the metadata (shape, colour count, most and least common colour) is computed from the argmax
  grid, so it has no gradient. Padding never changes between steps (`check_padding`), so the
  padding mask is the input's;
* the next-state head wires the input grid to its output through `copy_strength * one_hot(grid)`,
  computed inside the head from an integer grid. The call is given the argmax grid and the
  difference `copy_strength * (probabilities - one_hot(argmax))` is added to the logits, which is
  zero for a one-hot grid and otherwise lets the gradient through the copy path;
* the chain's colour head has a pointer term that also reads the integer grid; it is given the
  argmax grid and passes no gradient through that term. Pointer networks are not supported.

`mode` chooses what is fed to the next step: "soft" the probabilities, "straight_through" the
one-hot argmax in the forward pass with the softmax gradient in the backward pass, "hard" the
one-hot argmax (the ordinary rollout, no gradient).
"""
import itertools
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dreamer.data.metadata import grid_metadata
from src.dreamer.search.interpreter import ACTIONS, action_index
from src.dreamer.search.methods import Counter, finish, verify
from src.dreamer.search.relax import grid_ce, row_means

CLASSES = 12  # padding, then colours 0..10
FACTORS = ("color", "selection", "transform")


class _GivenEmbedding(nn.Module):
    """Stands in for the encoder's colour embedding: returns the embedding computed outside."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, tokens):
        return self.value


def step_logits(stage, probabilities, latents):
    """Next-grid logits (B, 10, 10, 12) for grids given as class probabilities (B, 10, 10, 12).

    `latents` is the colour, selection and transform vectors, each (B, d). With one-hot
    probabilities this is exactly `relax.latent_predict` on the integer grids.
    """
    head = stage.modules["next_state_head"]
    if getattr(head, "pointer", None) is not None:
        raise ValueError("joint planning does not support pointer readouts")
    encoder = stage.modules["state_encoder"]
    state = probabilities.argmax(-1) - 1                       # integer grid, -1 padding
    original_embed, original_colours = stage.embed_action, encoder.color_embed
    stage.embed_action = lambda which, batch: latents[FACTORS.index(which)]
    encoder.color_embed = _GivenEmbedding(probabilities.to(original_colours.weight.dtype) @ original_colours.weight)
    try:
        logits = stage.predict({"state": state, **grid_metadata(state)})["next_state_logits"]
    finally:
        stage.embed_action, encoder.color_embed = original_embed, original_colours
    hard = F.one_hot(state + 1, CLASSES)
    return logits + head.copy_strength * (probabilities - hard).to(logits.dtype)


def rollout(stage, grids, latents, mode="soft"):
    """Roll the world model forward through `latents`, a list of (colour, selection, transform) per step.

    `grids` is (B, 10, 10) integers. Returns the logits of every step and the probabilities fed to
    the next step (the last entry is the final predicted grid's, in the same form).
    """
    padding = (grids == -1).unsqueeze(-1)
    probabilities = F.one_hot(grids + 1, CLASSES).float()
    padded = probabilities.clone()                              # class 0 on padding cells, the input's
    all_logits, all_probabilities = [], []
    for step in latents:
        logits = step_logits(stage, probabilities, step)
        probabilities = F.pad(logits[..., 1:].float().softmax(-1), (1, 0))
        probabilities = torch.where(padding, padded, probabilities)
        if mode != "soft":
            hard = F.one_hot(probabilities.argmax(-1), CLASSES).to(probabilities.dtype)
            probabilities = hard if mode == "hard" else hard + probabilities - probabilities.detach()
        all_logits.append(logits)
        all_probabilities.append(probabilities)
    return all_logits, all_probabilities


def nearest_gap(rows):
    """The median distance from a row to its nearest other row."""
    return (torch.cdist(rows, rows) + torch.eye(len(rows), device=rows.device) * 1e9).min(1).values.median()


def initial_latents(model, restarts, length, generator, warm=None, warm_restarts=0, vae_prior=True):
    """Starting latents, three tensors (restarts, length, d).

    VAE networks sample the prior N(0, I) (unless `vae_prior` is False). Plain networks start at a
    random real row plus noise whose norm is about the median distance from a row to its nearest
    other row. With `warm`, a list
    of `length` (colour, selection, transform) vectors, the first `warm_restarts` restarts start there
    instead (the first exactly, the others with the same noise).
    """
    starts = []
    embedders = (model.stage.modules[n] for n in ("colour_embedder", "selection_embedder", "transform_embedder"))
    for f, (rows, embedder) in enumerate(zip(row_means(model), embedders)):
        shape = (restarts, length, rows.shape[1])
        noise = nearest_gap(rows) / rows.shape[1] ** 0.5 * torch.randn(shape, generator=generator, device=rows.device)
        if vae_prior and hasattr(embedder, "mu_head"):
            start = torch.randn(shape, generator=generator, device=rows.device)
        else:
            start = rows[torch.randint(len(rows), shape[:2], generator=generator, device=rows.device)] + noise
        if warm_restarts:
            centre = torch.stack([step[f] for step in warm]).unsqueeze(0)           # (1, length, d)
            start[:warm_restarts] = centre + noise[:warm_restarts]
            start[0] = centre[0]
        starts.append(start)
    return starts


def optimise(model, grids, goal, length, restarts, iterations, lr, mode, sharpness, generator, warm=None, warm_restarts=0,
             vae_prior=True):
    """Adam on the summed cross-entropy of the final predicted grids to the goal grids.

    `grids` and `goal` are the (count, 10, 10) example inputs and outputs. Returns the optimised
    latents (three tensors (restarts, length, d)) and the loss of every restart at the first and the
    last iteration. `sharpness` weights the mean entropy of the intermediate grids, a pull towards
    grids the next step can read as real.
    """
    stage, device = model.stage, model.device
    count = len(grids)
    grids, goal = grids.to(device).repeat(restarts, 1, 1), goal.to(device).repeat(restarts, 1, 1)   # restart-major
    real = (grids != -1).float()
    theta = [t.requires_grad_(True) for t in initial_latents(model, restarts, length, generator, warm, warm_restarts, vae_prior)]
    optimiser = torch.optim.Adam(theta, lr=lr)
    first = last = None
    for iteration in range(iterations):
        steps = [[t[:, j].repeat_interleave(count, 0) for t in theta] for j in range(length)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            all_logits, all_probabilities = rollout(stage, grids, steps, mode)
        loss = grid_ce(all_logits[-1], goal).view(restarts, count).sum(1)
        total = loss.sum()
        if sharpness and length > 1:
            for probabilities in all_probabilities[:-1]:
                entropy = -(probabilities * probabilities.clamp(min=1e-9).log()).sum(-1)
                total = total + sharpness * (entropy * real).sum() / real.sum() * restarts
        optimiser.zero_grad()
        total.backward()
        optimiser.step()
        last = loss.detach()
        first = last if iteration == 0 else first
    return [t.detach() for t in theta], first, last


def greedy_start(model, rows, puzzle, length, restarts, iterations, lr, mode, nearest, generator):
    """A program built step by step with the network alone, as (colour, selection, transform) vectors per step.

    At each step one latent triple is optimised for the one-step prediction from the current grids
    to the example outputs, snapped to its nearest real action, and the network's own prediction of
    that action's result becomes the grids of the next step.
    """
    stage, count = model.stage, len(puzzle["inputs"])
    grids, goal, steps = puzzle["inputs"].to(model.device), puzzle["outputs"], []
    for _ in range(length):
        theta, _, last = optimise(model, grids, goal, 1, restarts, iterations, lr, mode, 0.0, generator)
        best = int(last.argmin())
        action = snap([t[best:best + 1] for t in theta], rows, nearest, 1)[0][0][0][1]
        triple = [rows[f][ACTIONS[action][f]] for f in range(3)]
        steps.append(triple)
        with torch.no_grad():
            _, probabilities = rollout(stage, grids, [[v.expand(count, -1) for v in triple]], "hard")
        grids = probabilities[-1].argmax(-1) - 1
    return steps


def snap(theta, rows, nearest, neighbours):
    """For each restart and step, the `neighbours` real actions closest to its latent triple.

    The `nearest` rows of each factor are combined, and the combinations ordered by the sum of the
    three distances. Returns [restart][step] -> [(distance, action)] ascending.
    """
    restarts, length = theta[0].shape[:2]
    near = [torch.cdist(t.reshape(restarts * length, -1).float(), m.float()).topk(min(nearest, len(m)), largest=False)
            for t, m in zip(theta, rows)]
    snapped = []
    for r in range(restarts):
        per_step = []
        for j in range(length):
            i = r * length + j
            scored = sorted((dc + ds + dt, action_index(c, s, t))
                            for c, dc in zip(near[0].indices[i].tolist(), near[0].values[i].tolist())
                            for s, ds in zip(near[1].indices[i].tolist(), near[1].values[i].tolist())
                            for t, dt in zip(near[2].indices[i].tolist(), near[2].values[i].tolist()))
            per_step.append(scored[:neighbours])
        snapped.append(per_step)
    return snapped


def candidate_programs(snapped, per_restart):
    """Programs from the product over steps of each restart's snapped actions, best total distance first.

    Returns {program tuple: distance}, the smallest distance when several restarts agree.
    """
    best = {}
    for per_step in snapped:
        combos = sorted((sum(d for d, _ in picks), tuple(a for _, a in picks)) for picks in itertools.product(*per_step))
        for distance, program in combos[:per_restart]:
            best[program] = min(distance, best.get(program, distance))
    return best


@torch.no_grad()
def program_losses(model, rows, puzzle, programs, chunk=512):
    """Summed cross-entropy to the example outputs of the network's ordinary (hard) rollout of each real program: (P,)."""
    stage, device = model.stage, model.device
    count, length = len(puzzle["inputs"]), len(programs[0])
    actions = ACTIONS.to(device)[torch.tensor(programs, device=device)]    # (P, length, 3)
    out = []
    for start in range(0, len(programs), chunk):
        part = actions[start:start + chunk]
        grids = puzzle["inputs"].to(device).repeat(len(part), 1, 1)
        goal = puzzle["outputs"].to(device).repeat(len(part), 1, 1)
        steps = [[rows[f][part[:, j, f]].repeat_interleave(count, 0) for f in range(3)] for j in range(length)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = rollout(stage, grids, steps, "hard")
        out.append(grid_ce(logits[-1], goal).view(len(part), count).sum(1).float())
    return torch.cat(out)


def joint_plan(puzzle, run, model, max_length, min_length=2, restarts=16, iterations=200, lr=0.1,
               mode="soft", sharpness=0.0, nearest=3, neighbours=8, per_restart=64, rerank=False,
               budget=1600, warm_restarts=0, greedy_restarts=8, greedy_iterations=100, vae_prior=True, seed=0):
    """Find a program of `min_length` to `max_length` actions by joint latent optimisation, shortest first.

    Per length K: optimise `restarts` starts of K latent triples for `iterations` Adam steps (the
    first `warm_restarts` from a program built greedily by the network alone), snap, form candidate
    programs, optionally order them by the network's own hard rollout of each (`rerank`), and verify
    in the interpreter in that order until one reproduces every example or `budget` interpreter
    runs are spent on this length. Returns the fields of `methods.finish` (`runs` is the total over
    lengths) plus network cost (`grid_forwards`: grids pushed through the network; `gradient_steps`:
    those of them that were also differentiated, one backward pass each) and, per length tried, the
    diagnostics in `tries`.
    """
    for module in model.stage.modules.values():
        module.requires_grad_(False)
    rows = row_means(model)
    run = Counter(run)
    generator = torch.Generator(device=model.device).manual_seed(seed)
    count = len(puzzle["inputs"])
    started = time.time()
    forwards = gradient_steps = 0
    tries, found_program = [], None
    for length in range(min_length, max_length + 1):
        warm = None
        if warm_restarts:
            warm = greedy_start(model, rows, puzzle, length, greedy_restarts, greedy_iterations, lr, mode, nearest, generator)
            forwards += length * (greedy_iterations * greedy_restarts + 1) * count
            gradient_steps += length * greedy_iterations * greedy_restarts * count
        theta, first, last = optimise(model, puzzle["inputs"], puzzle["outputs"], length, restarts, iterations, lr,
                                      mode, sharpness, generator, warm, warm_restarts, vae_prior)
        forwards += iterations * length * restarts * count
        gradient_steps += iterations * length * restarts * count
        snapped = snap(theta, rows, nearest, neighbours)
        top = [tuple(per_step[j][0][1] for j in range(length)) for per_step in snapped]
        candidates = candidate_programs(snapped, per_restart)
        ordered = sorted(candidates, key=candidates.get)
        snapped_loss = program_losses(model, rows, puzzle, top)
        forwards += len(top) * length * count
        if rerank:
            losses = program_losses(model, rows, puzzle, ordered)
            forwards += len(ordered) * length * count
            ordered = [ordered[i] for i in losses.argsort().tolist()]
        spent_before, checked = run.runs, 0
        for program in ordered:
            if run.runs - spent_before >= budget:
                break
            checked += 1
            if verify(run, list(program), puzzle)[0]:
                found_program = list(program)
                break
        tries.append({"length": length, "latent_loss_first": first.tolist(), "latent_loss": last.tolist(),
                      "snapped_loss": snapped_loss.tolist(), "candidates": len(ordered), "checked": checked,
                      "runs": run.runs - spent_before, "found": found_program is not None})
        if found_program is not None:
            break
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    result = finish(run, puzzle, found_program, started)
    return {**result, "grid_forwards": forwards, "gradient_steps": gradient_steps, "tries": tries}
