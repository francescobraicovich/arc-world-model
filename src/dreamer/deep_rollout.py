"""Deep rollouts: how the model's loss and accuracy grow as it is fed its own predictions for up to 50 steps.

The stored success programs stop at 12 steps, so the programs here are new: a start grid and `depth` actions, each of
which changes the grid and none of which leaves a single colour (the environment would stop there), with the true grid
after every step computed by arc3's DSL. They are built once (`scripts/build_deep_rollouts.py`) and every run is scored
on the same file, so any two runs are compared on the same programs.

Two readings at every step h, on the same actions:

* open loop: the model is fed its own grid from step h - 1. This is what a search through the model sees.
* teacher forced: the model is fed the true grid from step h - 1. Training stopped at 12 steps and the grids at depth
  50 are not ones it was trained on, so the gap between the two readings separates "this grid is hard" from "the
  errors of earlier steps piled up".

For each reading: the next-grid cross-entropy of the logits against the true grid at step h (the training loss of the
model, per non-padding cell), the exact match of the whole grid, and the share of cells right. The copy baseline keeps the
start grid. Intervals are bootstraps over programs (one start grid each).

Starts come from the validation split, so no start grid was trained on. Actions are drawn from the triples every run was
trained on (`seen`) or from all 2,070 (`any`, scored on the compositional cells only: a holistic row for a triple it
never saw would fail by construction).
"""
import numpy as np
import torch

from src.dreamer.evaluation import ratio_interval
from src.dreamer.inference import BATCH
from src.dreamer.losses.grid import PAD_VALUE, grid_cross_entropy_per_row

DEPTH = 50
HORIZONS_PRINTED = (1, 5, 10, 20, 30, 40, 50)


# ---- building the programs ------------------------------------------------------------------------------------------ #
def unpad(grid):
    """The grid without its padding (padding is a top-left rectangle's complement)."""
    valid = grid != PAD_VALUE
    height, width = int(valid.any(1).sum()), int(valid.any(0).sum())
    return grid[:height, :width]


def pad_like(grid, canvas):
    """`grid` written into a canvas of padding with the shape of `canvas`."""
    out = np.full(canvas.shape, PAD_VALUE, dtype=np.int8)
    out[:grid.shape[0], :grid.shape[1]] = grid
    return out


def one_colour(grid):
    return grid.size > 0 and bool(grid.min() == grid.max())


def sample_program(interpreter, start, pool, depth, rng, tries=200):
    """Up to `depth` actions from `pool` (an array of action numbers), each changing the grid and leaving two colours or more.

    Returns (actions, states): action numbers and the padded grid after each step. Fewer than `depth` steps when a grid
    admits no such action among `tries` draws (the program ends there). A repeated grid is allowed: rotating twice
    undoes itself and the model must handle that.
    """
    current = unpad(start)
    actions, states = [], []
    for _ in range(depth):
        for _ in range(tries):
            number = int(pool[rng.integers(len(pool))])
            result = interpreter.apply(current, interpreter.decode_index(number))
            if result is None or result.shape != current.shape or np.array_equal(result, current) or one_colour(result):
                continue
            actions.append(number)
            states.append(pad_like(result, start))
            current = result
            break
        else:
            break
    return actions, states


def build_programs(interpreter, starts, pool, depth, rng):
    """The tensors of the programs from `starts` (N, H, W) int8: start, actions (N, depth, 3), states (N, depth, H, W), length."""
    count = len(starts)
    height, width = starts.shape[1:]
    actions = np.zeros((count, depth, 3), dtype=np.int16)
    states = np.full((count, depth, height, width), PAD_VALUE, dtype=np.int8)
    length = np.zeros(count, dtype=np.int64)
    for i in range(count):
        numbers, grids = sample_program(interpreter, starts[i], pool, depth, rng)
        length[i] = len(numbers)
        for step, (number, grid) in enumerate(zip(numbers, grids)):
            actions[i, step] = interpreter.decode_index(number)
            states[i, step] = grid
    return {"start": torch.as_tensor(starts, dtype=torch.int8), "actions": torch.as_tensor(actions),
            "states": torch.as_tensor(states), "length": torch.as_tensor(length)}


def programs_from_rows(data, episodes, depth):
    """The same structure from stored success episodes (lists of row indices), to check this code against the stored rollouts."""
    count = len(episodes)
    height, width = data["state"].shape[1:]
    actions = torch.zeros(count, depth, 3, dtype=torch.int16)
    states = torch.full((count, depth, height, width), PAD_VALUE, dtype=torch.int8)
    length = torch.zeros(count, dtype=torch.int64)
    start = torch.stack([data["state"][e[0]] for e in episodes]).to(torch.int8)
    for i, episode in enumerate(episodes):
        taken = episode[:depth]
        length[i] = len(taken)
        for step, row in enumerate(taken):
            actions[i, step] = torch.stack([data["action_colour"][row], data["action_selection"][row],
                                            data["action_transform"][row]]).to(torch.int16)
            states[i, step] = data["next_state"][row]
    return {"start": start, "actions": actions, "states": states, "length": length}


def replay_agreement(interpreter, data, indices):
    """The share of stored rows whose next grid the interpreter reproduces from the stored grid and action triple."""
    same = 0
    for row in indices:
        state = data["state"][row].numpy()
        action = tuple(int(data[key][row]) for key in ("action_colour", "action_selection", "action_transform"))
        result = interpreter.apply(unpad(state), action)
        if result is not None and np.array_equal(pad_like(result, state), data["next_state"][row].numpy()):
            same += 1
    return same / max(1, len(indices))


# ---- scoring -------------------------------------------------------------------------------------------------------- #
def _batch(state, actions):
    return {"state": state.long(), "action_colour": actions[:, 0].long(), "action_selection": actions[:, 1].long(),
            "action_transform": actions[:, 2].long()}


@torch.no_grad()
def step_scores(model, state, actions, truth):
    """The model's grid, cross-entropy per program, exact match and cell accuracy for one step on a batch."""
    predicted, logits = model.predict_with_logits(_batch(state, actions))
    truth = truth.long().to(predicted.device)
    loss = grid_cross_entropy_per_row(logits, truth).float().cpu().numpy()
    flat = truth.view(len(truth), -1)
    return predicted.cpu(), loss, *grid_agreement(predicted.cpu(), flat.cpu())


def grid_agreement(predicted, truth_flat):
    """(exact, share of non-padding cells right) per row, for flat grids."""
    cells = truth_flat != PAD_VALUE
    exact = (predicted == truth_flat).all(1).numpy()
    right = ((predicted == truth_flat) & cells).sum(1).float() / cells.sum(1).clamp(min=1)
    return exact, right.numpy()


@torch.no_grad()
def rollout_programs(model, programs, max_horizon=DEPTH, batch_size=BATCH):
    """Per-program arrays of shape (N, max_horizon): loss, exact, cell accuracy, for both readings and the copy baseline.

    Entries beyond a program's length are NaN (loss, accuracy) or False (exact); `alive` is exact at every step so far.
    """
    count = len(programs["start"])
    length = programs["length"].numpy()
    shape = (count, max_horizon)
    out = {f"{mode}_{key}": np.full(shape, np.nan) for mode in ("open", "forced", "copy") for key in ("loss", "exact", "cells")}
    out["open_alive"] = np.zeros(shape, dtype=bool)
    height, width = programs["start"].shape[1:]
    for first in range(0, count, batch_size):
        group = np.arange(first, min(first + batch_size, count))
        current = programs["start"][group].long()
        alive = np.ones(len(group), dtype=bool)
        for step in range(min(max_horizon, int(length[group].max()))):
            active = np.flatnonzero(length[group] > step)
            rows = group[active]
            actions = programs["actions"][rows, step]
            truth = programs["states"][rows, step]
            truth_flat = truth.long().view(len(rows), -1)
            # open loop: the model's own grid from the previous step
            predicted, loss, exact, cells = step_scores(model, current[active], actions, truth)
            alive[active] &= exact
            out["open_loss"][rows, step], out["open_exact"][rows, step], out["open_cells"][rows, step] = loss, exact, cells
            out["open_alive"][rows, step] = alive[active]
            updated = current.clone()
            updated[active] = predicted.view(len(rows), height, width).long()
            current = updated
            # teacher forced: the true grid from the previous step
            before = programs["start"][rows] if step == 0 else programs["states"][rows, step - 1]
            _, loss, exact, cells = step_scores(model, before, actions, truth)
            out["forced_loss"][rows, step], out["forced_exact"][rows, step], out["forced_cells"][rows, step] = loss, exact, cells
            # copy: the start grid, whatever the actions
            copy = programs["start"][rows].long().view(len(rows), -1)
            exact, cells = grid_agreement(copy, truth_flat)
            out["copy_exact"][rows, step], out["copy_cells"][rows, step] = exact, cells
    return out


def summarise_rollouts(scores, length, max_horizon=DEPTH, resamples=100):
    """Mean and 95% interval per horizon of every array of `rollout_programs`, over the programs still running at that step.

    An array with no value at all (the copy baseline has no loss) is left out.
    """
    keys = [key for key, array in scores.items() if array.dtype == bool or np.isfinite(array).any()]
    result = {"n_by_horizon": []}
    for key in keys:
        result.update({key: [], key + "_low": [], key + "_high": []})
    groups = np.arange(len(length))
    for h in range(max_horizon):
        usable = length > h
        count = int(usable.sum())
        result["n_by_horizon"].append(count)
        for key in keys:
            if count == 0:
                point = low = high = None
            else:
                point, low, high = ratio_interval(scores[key][usable, h].astype(float), np.ones(count), groups[usable], resamples)
            result[key].append(point)
            result[key + "_low"].append(low)
            result[key + "_high"].append(high)
    return result
