"""Evaluation of a world model on data v2, by category.

A run is scored on sets named `<file>/<category>/<split>`: random grids and re-ARC grids of the training file's
validation (and test) split, and real ARC grids (`arc_train` held-out tasks, `arc_eval`) of the evaluation file.
Every number is split two more ways, because both change what it means:

* **triple class.** `seen` rows use an action triple that is in the run's training rows; `heldout` rows use one of
  the 10% of triples removed from training (only the compositional embedding can be scored on them; a holistic row
  that was never trained would fail by construction). A triple that is neither (rare: its training rows all fell in
  validation) is counted in `n_other` and scored in no class.
* **row class.** About a third of the rows are no-ops (the action changes nothing) and copying the input scores 1.0
  on them, so exact match over `all` rows is inflated. `changing` rows are the ones a model has to compute;
  `success` and `negative` split the rows by whether they lie on a program that reaches the target.

Rollouts replay the success program of each group from its start grid, feeding the model's own grid back in, and
score the grid after h steps against the true one. They are read at h = 6 and h = 10 per category. An episode
counts at horizon h only if it has h steps and (for the `seen` table) all its first h actions are seen triples.

Confidence intervals are cluster bootstraps over groups (a start and its target), since the rows of one group are
not independent.
"""
from dataclasses import dataclass

import numpy as np
import torch

from src.dreamer.actions import NUM_S, NUM_T
from src.dreamer.data.holdout import triple_ids
from src.dreamer.inference import BATCH, rows

PAD_VALUE = -1
CATEGORIES = ("random", "rearc", "arc_train", "arc_eval")
SPLITS = ("train", "val", "test")
ROW_CLASSES = ("all", "changing", "success", "negative")


def code(name, names):
    return names.index(name)


def select(data, category, split):
    """Row indices of one category and split, as a list."""
    chosen = (data["category"] == code(category, CATEGORIES)) & (data["split"] == code(split, SPLITS))
    return chosen.nonzero().squeeze(1).tolist()


# ---- per-row counts ----------------------------------------------------------------------------------------------- #
def row_counts(model, data, indices):
    """Per-row tensors for `indices`: what each prediction got right. Works for a trained model and the copy baseline."""
    out = {key: [] for key in ("exact", "changed_correct", "changed_total", "cell_correct", "cell_total", "noop",
                               "colour_correct", "mask_tp", "mask_fp", "mask_fn")}
    has_chain = False
    for start in range(0, len(indices), BATCH):
        batch = rows(data, indices[start:start + BATCH])
        n = len(batch["state"])
        predicted = model.predict_all(batch)
        state, target = batch["state"].view(n, -1), batch["next_state"].view(n, -1)
        cells = state != PAD_VALUE
        correct = (predicted["grid"] == target) & cells
        changed = (target != state) & cells
        out["exact"].append((correct | ~cells).all(1).long())
        out["changed_correct"].append((correct & changed).sum(1))
        out["changed_total"].append(changed.sum(1))
        out["cell_correct"].append(correct.sum(1))
        out["cell_total"].append(cells.sum(1))
        out["noop"].append((~changed.any(1)).long())
        if "colour" in predicted:
            has_chain = True
            true_mask = batch["selection_mask"].view(n, -1) == 1
            mask = predicted["mask"]
            out["colour_correct"].append((predicted["colour"] == batch["colour"]).long())
            out["mask_tp"].append((mask & true_mask & cells).sum(1))
            out["mask_fp"].append((mask & ~true_mask & cells).sum(1))
            out["mask_fn"].append((~mask & true_mask & cells).sum(1))
    counts = {key: torch.cat(value) for key, value in out.items() if value}
    counts["has_chain"] = has_chain
    return counts


def triple_class(data, indices, seen_triples, heldout_triples):
    """'seen', 'heldout' or 'other' for each row, as an int8 array (0, 1, 2)."""
    ids = triple_ids({key: data[key][indices] for key in ("action_colour", "action_selection", "action_transform")},
                     NUM_S, NUM_T).numpy()
    result = np.full(len(ids), 2, dtype=np.int8)
    result[np.isin(ids, np.asarray(sorted(heldout_triples), dtype=np.int64))] = 1
    result[np.isin(ids, np.asarray(sorted(seen_triples), dtype=np.int64))] = 0   # seen wins if both (cannot happen)
    return result


# ---- summaries with cluster-bootstrap intervals --------------------------------------------------------------------- #
def ratio_interval(numerator, denominator, groups, resamples=300, seed=0):
    """Pooled ratio and its 95% interval, resampling whole groups."""
    numerator, denominator = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    total = denominator.sum()
    if total == 0:
        return None, None, None
    _, inverse = np.unique(groups, return_inverse=True)
    num_g = np.bincount(inverse, weights=numerator)
    den_g = np.bincount(inverse, weights=denominator)
    point = num_g.sum() / den_g.sum()
    if resamples <= 0 or len(num_g) < 2:
        return point, None, None
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(num_g), size=(resamples, len(num_g)))
    denominators = den_g[pick].sum(1)
    valid = denominators > 0
    values = num_g[pick].sum(1)[valid] / denominators[valid]
    return point, float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def summarise(counts, groups, keep, resamples=300):
    """The metrics of the rows `keep` (a bool array over the set's rows)."""
    keep = np.asarray(keep)
    if not keep.any():
        return {"n": 0}
    pick = {key: value.numpy()[keep] for key, value in counts.items() if torch.is_tensor(value)}
    group = np.asarray(groups)[keep]
    exact, low, high = ratio_interval(pick["exact"], np.ones_like(pick["exact"]), group, resamples)
    changed, c_low, c_high = ratio_interval(pick["changed_correct"], pick["changed_total"], group, resamples)
    summary = {"n": int(keep.sum()), "groups": int(len(np.unique(group))),
               "exact_match": exact, "exact_low": low, "exact_high": high,
               "changed_accuracy": changed, "changed_low": c_low, "changed_high": c_high,
               "cell_accuracy": float(pick["cell_correct"].sum() / max(pick["cell_total"].sum(), 1)),
               "noop_share": float(pick["noop"].mean())}
    if counts["has_chain"]:
        tp, fp, fn = pick["mask_tp"].sum(), pick["mask_fp"].sum(), pick["mask_fn"].sum()
        summary["colour_accuracy"] = float(pick["colour_correct"].mean())
        summary["mask_f1"] = float(2 * tp / max(2 * tp + fp + fn, 1))
    return summary


def score_set(model, data, indices, seen, heldout, score_heldout, resamples=300):
    """One set's table: {triple class: {row class: summary}}, plus the number of rows in no class."""
    counts = row_counts(model, data, indices)
    cls = triple_class(data, indices, seen, heldout)
    kind = data["kind"][indices].numpy()
    changing = counts["noop"].numpy() == 0
    groups = data["group_id"][indices].numpy()
    row_masks = {"all": np.ones(len(indices), dtype=bool), "changing": changing, "success": kind == 0, "negative": kind > 0}
    table = {}
    for name, value in (("seen", 0), ("heldout", 1)):
        if name == "heldout" and not score_heldout:
            continue
        table[name] = {row: summarise(counts, groups, (cls == value) & mask, resamples) for row, mask in row_masks.items()}
    table["n_other"] = int((cls == 2).sum())
    return table


# ---- rollouts --------------------------------------------------------------------------------------------------- #
def success_episodes(data, indices):
    """The success trajectory of each group among `indices`, as lists of row indices in step order."""
    indices = np.asarray(indices)
    chosen = indices[data["kind"][indices].numpy() == 0]
    if len(chosen) == 0:
        return []
    trajectory = data["trajectory_id"][chosen].numpy()
    step = data["step_index"][chosen].numpy()
    order = np.lexsort((step, trajectory))
    chosen, trajectory, step = chosen[order], trajectory[order], step[order]
    cuts = np.flatnonzero(np.diff(trajectory)) + 1
    episodes = [part.tolist() for part in np.split(chosen, cuts)]
    for part, steps in zip(episodes, np.split(step, cuts)):
        if not np.array_equal(steps, np.arange(len(steps))):
            raise ValueError(f"success trajectory with steps {steps.tolist()}: rows are missing or out of order")
    return episodes


@torch.no_grad()
def rollout(model, data, episodes, max_horizon):
    """correct[e, h]: the grid after h + 1 steps of the model's own predictions equals the true one.

    Also `alive[e, h]` (right at every step up to h) and the length of each episode (capped at `max_horizon`).
    """
    count = len(episodes)
    correct = np.zeros((count, max_horizon), dtype=bool)
    alive = np.zeros((count, max_horizon), dtype=bool)
    lengths = np.array([min(len(e), max_horizon) for e in episodes])
    for start in range(0, count, BATCH):
        group = list(range(start, min(start + BATCH, count)))
        current = data["state"][[episodes[e][0] for e in group]].long()
        still = torch.ones(len(group), dtype=torch.bool)
        for step in range(int(lengths[group].max())):
            active = [i for i, e in enumerate(group) if lengths[e] > step]
            batch = rows(data, [episodes[group[i]][step] for i in active])
            batch["state"] = current[active]
            predicted = model.predict_all(batch)["grid"]
            truth = batch["next_state"].view(len(active), -1)
            right = (predicted == truth).all(1)
            current = current.clone()
            current[active] = predicted.view(-1, *current.shape[1:])
            still[active] &= right
            for i, ok, alive_now in zip(active, right.tolist(), still[active].tolist()):
                correct[group[i], step] = ok
                alive[group[i], step] = alive_now
    return correct, alive, lengths


def score_rollouts(correct, alive, lengths, eligible, groups, resamples=300):
    """Per-horizon exact match over the episodes `eligible[e, h]` (bool, same shape as `correct`)."""
    result = {"exact_by_horizon": [], "exact_low": [], "exact_high": [], "all_steps_exact_by_horizon": [], "n_by_horizon": []}
    for h in range(correct.shape[1]):
        usable = eligible[:, h] & (lengths > h)
        n = int(usable.sum())
        result["n_by_horizon"].append(n)
        if n == 0:
            for key in ("exact_by_horizon", "exact_low", "exact_high", "all_steps_exact_by_horizon"):
                result[key].append(None)
            continue
        point, low, high = ratio_interval(correct[usable, h], np.ones(n), groups[usable], resamples)
        result["exact_by_horizon"].append(point)
        result["exact_low"].append(low)
        result["exact_high"].append(high)
        result["all_steps_exact_by_horizon"].append(float(alive[usable, h].mean()))
    return result


def score_rollout_set(model, data, indices, seen, score_heldout, max_horizon, resamples=300):
    episodes = success_episodes(data, indices)
    if not episodes:
        return {}
    correct, alive, lengths = rollout(model, data, episodes, max_horizon)
    groups = data["group_id"][[e[0] for e in episodes]].numpy()
    ids = np.full((len(episodes), max_horizon), -1, dtype=np.int64)
    for e, episode in enumerate(episodes):
        taken = episode[:max_horizon]
        ids[e, :len(taken)] = triple_ids({key: data[key][taken] for key in
                                          ("action_colour", "action_selection", "action_transform")}, NUM_S, NUM_T).numpy()
    seen_array = np.asarray(sorted(seen), dtype=np.int64)
    is_seen = np.isin(ids, seen_array) | (ids < 0)                # padding beyond the episode does not count
    prefix_seen = np.logical_and.accumulate(is_seen, axis=1)      # every action up to and including h is seen
    everything = np.ones_like(prefix_seen)
    result = {"seen": score_rollouts(correct, alive, lengths, prefix_seen, groups, resamples)}
    if score_heldout:
        result["any"] = score_rollouts(correct, alive, lengths, everything, groups, resamples)
    return result


# ---- the whole evaluation ----------------------------------------------------------------------------------------- #
@dataclass
class EvalSet:
    name: str
    data: dict
    indices: list


def eval_sets(files, splits):
    """`files` maps a file label to its data dict; every (category, split) with rows becomes a set."""
    sets = []
    for label, data in files.items():
        for category in CATEGORIES:
            for split in splits:
                indices = select(data, category, split)
                if indices:
                    sets.append(EvalSet(f"{label}/{category}/{split}", data, indices))
    return sets


def evaluate(model, copy_model, sets, seen, heldout, score_heldout, max_horizon=10, resamples=300, progress=print):
    """The report of one model over `sets`, with the copy baseline beside it."""
    report = {"sets": {}, "rollout": {}}
    for one in sets:
        progress(f"  {one.name}: {len(one.indices):,} rows")
        report["sets"][one.name] = {
            "model": score_set(model, one.data, one.indices, seen, heldout, score_heldout, resamples),
            "copy": score_set(copy_model, one.data, one.indices, seen, heldout, score_heldout, resamples)}
        report["rollout"][one.name] = {
            "model": score_rollout_set(model, one.data, one.indices, seen, score_heldout, max_horizon, resamples),
            "copy": score_rollout_set(copy_model, one.data, one.indices, seen, score_heldout, max_horizon, resamples)}
    return report


# ---- the reward head ------------------------------------------------------------------------------------------------ #
OUTCOMES = ("solved", "one_colour", "no_op", "improving", "worsening")
KINDS = ("success", "branch", "walk")


def outcome_class(data, indices):
    """The outcome of each row under the reward (arc3 `reward.py`), as an index into OUTCOMES: the step reached the
    target, ended in a one-colour grid, changed nothing, raised the overlap with the target, or did none of these."""
    index = torch.as_tensor(indices)
    n = len(index)
    unchanged = (data["state"][index].view(n, -1) == data["next_state"][index].view(n, -1)).all(1)
    result = torch.full((n,), OUTCOMES.index("worsening"))
    result[data["reward"][index] > 0] = OUTCOMES.index("improving")
    result[unchanged] = OUTCOMES.index("no_op")
    result[data["truncated"][index].bool()] = OUTCOMES.index("one_colour")
    result[data["terminated"][index].bool()] = OUTCOMES.index("solved")
    return result.numpy()


def score_reward_set(model, data, indices, constant):
    """Predicted against true reward on the rows `indices`: over all of them, by outcome and by trajectory kind.

    `constant` is the reference a head must beat: the error of always predicting that number (the training mean).
    """
    predicted = torch.cat([model.predict_all(rows(data, indices[start:start + BATCH]))["reward"]
                           for start in range(0, len(indices), BATCH)]).numpy()
    true = data["reward"][torch.as_tensor(indices)].numpy()

    def summary(keep):
        if not keep.any():
            return {"n": 0}
        p, t = predicted[keep], true[keep]
        correlation = float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 and t.std() > 0 else None
        return {"n": int(keep.sum()), "mean_true": float(t.mean()), "mean_predicted": float(p.mean()),
                "absolute_error": float(np.abs(p - t).mean()), "constant_absolute_error": float(np.abs(constant - t).mean()),
                "correlation": correlation}

    outcome = outcome_class(data, indices)
    kind = data["kind"][torch.as_tensor(indices)].numpy()
    return {"all": summary(np.ones(len(true), dtype=bool)),
            "by_outcome": {name: summary(outcome == i) for i, name in enumerate(OUTCOMES)},
            "by_kind": {name: summary(kind == i) for i, name in enumerate(KINDS)}}
