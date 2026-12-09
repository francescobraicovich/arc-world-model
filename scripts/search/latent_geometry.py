#!/usr/bin/env python3
"""Is a trained network's continuous action space searchable by gradient descent, and if not, why not?

    python scripts/search/latent_geometry.py runs/post2/chain_vae_seed0

Four measurements, written to <run>/latent_geometry.json. The "latent" of a real
action is the vector the network reads for it: its embedding row, or for a
variational network the mean of its Gaussian (what the network uses at evaluation).

  geometry    per factor: nearest-neighbour distance between rows, row norms, effective
              dimension; for variational networks also the learned sigma against the
              nearest-neighbour distance (do the Gaussians overlap?) and the KL per row.
  simulation  exact next-grid match against the interpreter on validation grids, for
              actions drawn uniformly from all 2,484 (the actions a search visits) and for
              the buffer's own actions on the same grids; also the buffer's own actions with
              Gaussian noise added to their latents, and the uniform actions by factor value
              and by how often the training split contained them.
  basin       the 100 one-step tasks: gradient descent (same objective as relax_search.py,
              latent mode) from the true action's latent plus noise of radius r times the
              median nearest-neighbour distance of each factor; does the end point snap to a
              fitting action, and to the true action?
  slices      the loss at 21 points on the straight line from a random start (a prior sample
              for variational networks, a random row plus noise for plain ones) to the true
              action's latent: monotone or not, size of the largest barrier.
"""
import argparse
import json
import math
import pathlib
import sys
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402
from src.dreamer.data.holdout import apply_holdout  # noqa: E402
from src.dreamer.data.metadata import grid_metadata  # noqa: E402
from src.dreamer.inference import TrainedModel  # noqa: E402
from src.dreamer.search.interpreter import ACTIONS, NUM_ACTIONS, load_dsl, pad10  # noqa: E402
from src.dreamer.search.ranking import one_step_tasks  # noqa: E402
from src.dreamer.search.relax import SIZES, grid_ce, latent_predict, row_means  # noqa: E402
from src.dreamer.stages.world_model import predicted_next_state  # noqa: E402
from src.dreamer.utils import get_device, seed_everything  # noqa: E402

RADII = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
FACTORS = ("colour", "selection", "transform")
EMBEDDERS = ("colour_embedder", "selection_embedder", "transform_embedder")
BUFFER_COLUMNS = ("action_colour", "action_selection", "action_transform")
FREQUENCY_BINS = (("absent from the whole buffer", None, None), ("in the buffer but held out of training", None, None),
                  ("1 to 9 training rows", 1, 9), ("10 to 99 training rows", 10, 99), ("100 or more training rows", 100, 10 ** 9))
KL_ACTIVE = 0.01      # nats per dimension, averaged over the rows of a factor
SLICE_POINTS = 21
BATCH = 512


def quantiles(values):
    values = np.asarray(values, dtype=float)
    return {"p10": float(np.quantile(values, 0.1)), "median": float(np.median(values)), "p90": float(np.quantile(values, 0.9))}


def nearest_neighbours(rows):
    """For each row of (n, d): distance to, and index of, the nearest other row."""
    distance = torch.cdist(rows, rows)
    distance.fill_diagonal_(float("inf"))
    values, indices = distance.min(dim=1)
    return values, indices


def kl_per_dimension(embedder, mu):
    """(rows, d) KL of each row's Gaussian to the standard normal, in nats; zero where the network ignores the dimension."""
    with torch.no_grad():
        logvar = embedder.logvar_head(embedder.weight)
    return 0.5 * (mu ** 2 + logvar.exp() - logvar - 1)


@dataclass
class LatentSpace:
    """The real rows of the three factors, the nearest-neighbour distance of each, and the dimensions the network reads.

    A variational network ignores the dimensions whose KL is about zero (its Gaussian there is the prior and the
    rows do not differ); `active` marks the others, and every dimension for a plain network. Noise is spread over
    the active dimensions so that a radius means the same thing for every network."""
    rows: list
    scales: list
    active: list

    @classmethod
    def of(cls, model):
        rows = row_means(model)
        active = []
        for name, mu in zip(EMBEDDERS, rows):
            embedder = model.stage.modules[name]
            active.append(kl_per_dimension(embedder, mu).mean(dim=0) > KL_ACTIVE if hasattr(embedder, "logvar_head")
                          else torch.ones(mu.shape[1], dtype=torch.bool, device=mu.device))
        return cls(rows, [nearest_neighbours(m)[0].median() for m in rows], active)

    def noisy(self, factor, latents, radius):
        """`latents` (B, d) plus Gaussian noise of expected length radius * nearest-neighbour distance, in the active dimensions."""
        mask = self.active[factor]
        return latents + radius * self.scales[factor] * torch.randn_like(latents) * mask / math.sqrt(int(mask.sum()))

    def nearest(self, latents, active_only):
        """(B, 3): the nearest real row of each factor, by distance over every dimension or over the active ones."""
        keep = self.active if active_only else [slice(None)] * 3
        return torch.stack([torch.cdist(z[:, k], m[:, k]).argmin(dim=1) for z, m, k in zip(latents, self.rows, keep)], dim=1)

    def distance_to_nearest_row(self, factor, latents):
        """Distance over the active dimensions to the nearest row, in nearest-neighbour units."""
        mask = self.active[factor]
        return torch.cdist(latents[:, mask], self.rows[factor][:, mask]).min(dim=1).values / self.scales[factor]


def predict(model, states, latents, low_precision):
    """Next-grid logits from latent vectors; bfloat16 on the GPU for optimisation, full precision to measure."""
    device = states.device
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=low_precision and device.type == "cuda"):
        return latent_predict(model, states, latents)


# 4. geometry ---------------------------------------------------------------------------------

def row_geometry(model, space):
    report = {}
    for name, factor, mu, active in zip(EMBEDDERS, FACTORS, space.rows, space.active):
        embedder = model.stage.modules[name]
        distance, neighbour = nearest_neighbours(mu)
        pairs = torch.cdist(mu, mu)
        eigenvalues = torch.linalg.eigvalsh(torch.cov(mu.T)).clamp(min=0)
        entry = {
            "rows": len(mu), "dimension": mu.shape[1],
            "nearest_neighbour_distance": quantiles(distance.cpu()),
            "closest_pairs_under_10_percent_of_median_distance": [
                {"rows": [i, j], "distance_over_median": float(pairs[i, j] / distance.median())}
                for i, j in torch.triu_indices(len(mu), len(mu), offset=1).T.tolist() if pairs[i, j] < 0.1 * distance.median()],
            "row_norm": quantiles(mu.norm(dim=1).cpu()),
            "participation_ratio_of_rows": float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum()),
            "active_dimensions": int(active.sum()),
        }
        if hasattr(embedder, "logvar_head"):
            with torch.no_grad():
                sigma = (0.5 * embedder.logvar_head(embedder.weight)).exp()
            sigma_norm = sigma.norm(dim=1)
            in_sigmas = ((mu - mu[neighbour]) ** 2 / sigma ** 2).sum(dim=1).sqrt()
            active_sigma_norm = sigma[:, active].norm(dim=1)
            active_distance = nearest_neighbours(mu[:, active])[0]
            kl = kl_per_dimension(embedder, mu)
            entry.update({
                "sigma_norm_all_dimensions (dominated by the ignored dimensions, where sigma is about 1)": quantiles(sigma_norm.cpu()),
                "sigma_norm_in_active_dimensions": quantiles(active_sigma_norm.cpu()),
                "sigma_norm_over_nearest_neighbour_distance_in_active_dimensions": quantiles((active_sigma_norm / active_distance).cpu()),
                "share_of_rows_whose_nearest_neighbour_is_inside_the_noise_norm_in_active_dimensions": float((active_distance < active_sigma_norm).float().mean()),
                "nearest_neighbour_distance_in_sigmas": quantiles(in_sigmas.cpu()),
                "kl_nats_per_row": float(kl.sum(dim=1).mean()),
                "prior_sample_norm": math.sqrt(mu.shape[1]),
            })
        report[factor] = entry
    return report


# 1. simulation accuracy ----------------------------------------------------------------------

def collect_cases(data, grid_indices, run, unpad, per_grid, rng):
    """Cases (grid, action, kind, interpreter result) with the skipped ones counted by reason."""
    skipped = {"interpreter_none": 0, "unchanged": 0, "shape_changed": 0}
    cases = []
    for i in grid_indices:
        grid = data["state"][i].numpy()
        inner = unpad(grid)
        buffer_action = tuple(int(data[column][i]) for column in BUFFER_COLUMNS)
        drawn = [("buffer", buffer_action)] + [("uniform", tuple(int(x) for x in ACTIONS[rng.integers(NUM_ACTIONS)])) for _ in range(per_grid)]
        for kind, action in drawn:
            result = run(action, grid)
            if result is None:
                skipped["interpreter_none"] += 1
            elif result.shape != inner.shape:
                skipped["shape_changed"] += 1
            elif np.array_equal(result, inner):
                skipped["unchanged"] += 1
            else:
                cases.append((int(i), action, kind, pad10(result)))
    return cases, skipped


@torch.no_grad()
def exact_match(model, space, states, actions, targets, radius):
    """Per case: does the network's argmax next grid equal the target? Latents get noise of `radius`."""
    hits = []
    for start in range(0, len(states), BATCH):
        state, action, target = states[start:start + BATCH], actions[start:start + BATCH], targets[start:start + BATCH]
        latents = [space.noisy(f, m[action[:, f]], radius) for f, m in enumerate(space.rows)]
        logits = predict(model, state, latents, low_precision=True)
        hits.append((predicted_next_state(logits, state) == target.view(len(target), -1)).all(dim=1))
    return torch.cat(hits)


def simulation_accuracy(model, space, dataset, train, val, run, unpad, args, device, rng):
    data = dataset.data
    grid_indices = rng.choice(val.indices, size=min(args.grids, len(val.indices)), replace=False)
    cases, skipped = collect_cases(data, grid_indices, run, unpad, args.actions_per_grid, rng)
    states = torch.stack([data["state"][i].long() for i, _, _, _ in cases]).to(device)
    actions = torch.tensor([a for _, a, _, _ in cases]).to(device)
    targets = torch.stack([t for _, _, _, t in cases]).to(device)
    uniform = torch.tensor([kind == "uniform" for _, _, kind, _ in cases]).to(device)

    # The latent route must reproduce the network's own action path exactly.
    sample = slice(0, min(64, len(cases)))
    batch = {"state": states[sample], **grid_metadata(states[sample]), "action_colour": actions[sample, 0],
             "action_selection": actions[sample, 1], "action_transform": actions[sample, 2]}
    with torch.no_grad():
        own = model.stage.predict(batch)["next_state_logits"].float()
        routed = latent_predict(model, states[sample], [m[actions[sample, f]] for f, m in enumerate(space.rows)]).float()
    print(f"latent route against the network's own action path: largest logit difference {(own - routed).abs().max():.2e}", flush=True)

    hit = exact_match(model, space, states, actions, targets, 0.0)
    report = {"grids": len(grid_indices), "skipped": skipped,
              "uniform_actions": {"cases": int(uniform.sum()), "exact": float(hit[uniform].float().mean())},
              "buffer_actions": {"cases": int((~uniform).sum()), "exact": float(hit[~uniform].float().mean())}}

    report["by_factor_value_uniform_actions"] = {}
    for f, factor in enumerate(FACTORS):
        report["by_factor_value_uniform_actions"][factor] = [
            {"value": v, "cases": int(m.sum()), "exact": float(hit[m].float().mean()) if m.any() else None}
            for v in range(SIZES[f]) for m in [uniform & (actions[:, f] == v)]]

    def action_counts(indices):
        columns = torch.stack([data[column][indices].long() for column in BUFFER_COLUMNS], dim=1)
        return torch.bincount((columns[:, 0] * SIZES[1] + columns[:, 1]) * SIZES[2] + columns[:, 2], minlength=NUM_ACTIONS).to(device)

    in_training = action_counts(torch.as_tensor(train.indices))[(actions[:, 0] * SIZES[1] + actions[:, 1]) * SIZES[2] + actions[:, 2]]
    in_buffer = action_counts(torch.arange(len(dataset)))[(actions[:, 0] * SIZES[1] + actions[:, 1]) * SIZES[2] + actions[:, 2]]
    groups = [in_buffer == 0, (in_buffer > 0) & (in_training == 0)] + [(in_training >= low) & (in_training <= high) for _, low, high in FREQUENCY_BINS[2:]]
    report["by_training_frequency_uniform_actions"] = [
        {"actions": label, "cases": int((uniform & g).sum()), "exact": float(hit[uniform & g].float().mean()) if (uniform & g).any() else None}
        for (label, _, _), g in zip(FREQUENCY_BINS, groups)]

    report["buffer_actions_with_noise_on_the_latents"] = {}
    for radius in RADII[1:]:
        noisy_hit = exact_match(model, space, states, actions, targets, radius)
        report["buffer_actions_with_noise_on_the_latents"][str(radius)] = float(noisy_hit[~uniform].float().mean())
    return report


# 2. basin test and 3. loss slices -------------------------------------------------------------

def load_truth():
    traces = torch.load("data/test-traces.pt", weights_only=False)
    truth = {}
    for r, (key, example) in enumerate(zip(traces["challenge_key"], traces["example_idx"].tolist())):
        if example == 0 and key not in truth:
            truth[key] = (int(traces["action_colour"][r]), int(traces["action_selection"][r]), int(traces["action_transform"][r]))
    return truth


def task_arrays(challenges, index, device):
    n = int(challenges["num_train_examples"][index])
    inputs, outputs = challenges["train_inputs"][index][:n], challenges["train_outputs"][index][:n]
    states = torch.stack([pad10(g) for g in inputs]).to(device)
    targets = torch.stack([pad10(o) for o in outputs]).to(device)
    return n, inputs, outputs, states, targets


def fits_every_pair(run, unpad, action, inputs, outputs):
    for grid, output in zip(inputs, outputs):
        result, target = run(action, grid.numpy()), unpad(output.numpy())
        if result is None or result.shape != target.shape or not np.array_equal(result, target):
            return False
    return True


def basin_test(model, space, challenges, tasks, truth, run, unpad, args, device):
    """Gradient descent from the true latent plus noise. Variational networks get a second arm in which the gradient is
    zeroed outside the active dimensions: Adam moves every coordinate by about its step size whatever the gradient,
    so without the mask the ignored dimensions drift while the loss is flat in them."""
    radii = torch.tensor(RADII, device=device).repeat_interleave(args.draws)          # one entry per run
    runs = len(radii)
    arms = ("free", "gradient_in_active_dimensions_only") if hasattr(model.stage.modules[EMBEDDERS[0]], "mu_head") else ("free",)
    snaps = {"all_dimensions": False, "active_dimensions": True}
    per_task = []
    for done, index in enumerate(tasks, start=1):
        n, inputs, outputs, states, targets = task_arrays(challenges, index, device)
        true_action = truth[challenges["keys"][index]]
        state_rows, target_rows = states.repeat(runs, 1, 1), targets.repeat(runs, 1, 1)
        centre = [m[a].unsqueeze(0).expand(runs, -1) for m, a in zip(space.rows, true_action)]
        start = [space.noisy(f, c, radii.unsqueeze(1)).detach() for f, c in enumerate(centre)]
        true_loss = grid_ce(predict(model, states, [m[a].expand(n, -1) for m, a in zip(space.rows, true_action)], False), targets).sum().item()
        cache = {}
        def fits(action):
            if action not in cache:
                cache[action] = fits_every_pair(run, unpad, action, inputs, outputs)
            return cache[action]

        entry = {"key": challenges["keys"][index], "true_action": list(true_action), "true_action_loss": true_loss}
        for arm in arms:
            theta = [t.clone().requires_grad_(True) for t in start]

            def total_loss(low_precision):
                logits = predict(model, state_rows, [t.repeat_interleave(n, dim=0) for t in theta], low_precision)
                return grid_ce(logits, target_rows).view(runs, n).sum(dim=1)

            with torch.no_grad():
                start_loss = total_loss(False)
                start_snap = {name: space.nearest(theta, active_only) for name, active_only in snaps.items()}
            optimiser = torch.optim.Adam(theta, lr=args.lr)
            for _ in range(args.steps):
                loss = total_loss(True)
                optimiser.zero_grad()
                loss.sum().backward()
                if arm != "free":
                    for t, m in zip(theta, space.active):
                        t.grad *= m
                optimiser.step()
            with torch.no_grad():
                final_loss = total_loss(False)
                end_snap = {name: space.nearest(theta, active_only) for name, active_only in snaps.items()}
                moved = [t - c for t, c in zip(theta, centre)]
                active_distance = torch.stack([d[:, m].norm(dim=1) / scale for d, m, scale in zip(moved, space.active, space.scales)], dim=1).mean(dim=1)
                ignored = [t[:, ~m] for t, m in zip(theta, space.active)]
                ignored_rms = torch.stack([(x ** 2).mean(dim=1).sqrt() if x.shape[1] else torch.zeros(runs, device=device) for x in ignored], dim=1).mean(dim=1)
                ignored_max = torch.stack([x.abs().max(dim=1).values if x.shape[1] else torch.zeros(runs, device=device) for x in ignored], dim=1).max(dim=1).values
            result = {"start_loss": start_loss.tolist(), "final_loss": final_loss.tolist(),
                      "distance_from_true_latent_in_active_dimensions": active_distance.tolist(),
                      "ignored_dimensions_rms_value": ignored_rms.tolist(), "ignored_dimensions_largest_absolute_value": ignored_max.tolist()}
            for name in snaps:
                actions = [tuple(int(x) for x in row) for row in end_snap[name].cpu()]
                result[name] = {"fits": [fits(a) for a in actions], "is_true": [a == true_action for a in actions],
                                "start_is_true": [tuple(int(x) for x in row) == true_action for row in start_snap[name].cpu()]}
            entry[arm] = result
        per_task.append(entry)
        if done % 10 == 0:
            print(f"basin {done}/{len(tasks)}", flush=True)

    summary = {}
    for arm in arms:
        summary[arm] = {}
        for k, radius in enumerate(RADII):
            columns = slice(k * args.draws, (k + 1) * args.draws)
            pick = lambda key: np.array([t[arm][key][columns] for t in per_task], dtype=float)          # (tasks, draws)
            final, true_loss = pick("final_loss"), np.array([t["true_action_loss"] for t in per_task])[:, None]
            entry = {
                "median_start_loss": float(np.median(pick("start_loss"))),
                "median_final_loss": float(np.median(final)),
                "median_true_action_loss": float(np.median(true_loss)),
                "runs_ending_below_1_nat": float((final < 1.0).mean()),
                "runs_ending_below_the_true_action_loss": float((final < true_loss - 1e-3).mean()),
                "median_end_distance_from_true_latent_in_active_dimensions_in_nearest_neighbour_units": float(np.median(pick("distance_from_true_latent_in_active_dimensions"))),
                "median_rms_value_in_ignored_dimensions (the network was trained on about 1)": float(np.median(pick("ignored_dimensions_rms_value"))),
                "median_largest_absolute_value_in_ignored_dimensions": float(np.median(pick("ignored_dimensions_largest_absolute_value")))}
            for name in snaps:
                held = lambda key: np.array([t[arm][name][key][columns] for t in per_task], dtype=float)
                entry[name] = {
                    "runs_whose_snapped_action_fits": float(held("fits").mean()),
                    "tasks_where_some_run_fits": float(held("fits").max(axis=1).mean()),
                    "runs_that_return_to_the_true_action": float(held("is_true").mean()),
                    "tasks_where_some_run_returns_to_the_true_action": float(held("is_true").max(axis=1).mean()),
                    "starts_that_already_snap_to_the_true_action": float(held("start_is_true").mean())}
            summary[arm][str(radius)] = entry
    return {"summary": summary, "per_task": per_task}


def loss_slices(model, space, challenges, tasks, truth, args, device, start_kind):
    """start_kind "specified": a prior sample (variational) or a random row plus noise (plain);
    "relax_search": the mean of the rows plus 0.1 of their standard deviation in noise, the start of relax_search.py latent mode."""
    is_variational = hasattr(model.stage.modules[EMBEDDERS[0]], "mu_head")
    steps = torch.linspace(0, 1, SLICE_POINTS, device=device)
    losses, start_distance, start_norm, end_norm = [], [], [], []
    for index in tasks:
        n, _, _, states, targets = task_arrays(challenges, index, device)
        true_action = truth[challenges["keys"][index]]
        ends = [m[a].unsqueeze(0).expand(args.slice_starts, -1) for m, a in zip(space.rows, true_action)]
        if start_kind == "relax_search":
            starts = [m.mean(0, keepdim=True) + 0.1 * m.mean(0).std() * torch.randn_like(e) for m, e in zip(space.rows, ends)]
        elif is_variational:
            starts = [torch.randn_like(e) for e in ends]
        else:
            picked = [torch.randint(len(m), (args.slice_starts,), device=device) for m in space.rows]
            starts = [space.noisy(f, m[p], 1.0) for f, (m, p) in enumerate(zip(space.rows, picked))]
        path = [(s.unsqueeze(1) + steps.view(1, -1, 1) * (e - s).unsqueeze(1)).reshape(-1, s.shape[-1]) for s, e in zip(starts, ends)]
        with torch.no_grad():
            logits = predict(model, states.repeat(len(path[0]), 1, 1), [p.repeat_interleave(n, dim=0) for p in path], False)
            losses.append(grid_ce(logits, targets.repeat(len(path[0]), 1, 1)).view(args.slice_starts, SLICE_POINTS, n).sum(dim=2).cpu())
            start_distance.append(torch.stack([space.distance_to_nearest_row(f, s) for f, s in enumerate(starts)], dim=1).mean(dim=1).cpu())
            start_norm.append(torch.stack([s[:, m].norm(dim=1) for s, m in zip(starts, space.active)], dim=1).mean(dim=1).cpu())
            end_norm.append(torch.stack([e[:, m].norm(dim=1) for e, m in zip(ends, space.active)], dim=1).mean(dim=1).cpu())
    loss = torch.cat(losses).numpy()                                                       # (runs, 21)
    barrier = np.maximum((loss[:, 1:] - np.minimum.accumulate(loss, axis=1)[:, :-1]).max(axis=1), 0.0)
    description = {"relax_search": "mean of the rows plus 0.1 standard deviations of noise",
                   "specified": "prior sample N(0, I)" if is_variational else "random row plus noise of one nearest-neighbour distance"}[start_kind]
    return {
        "runs": len(loss), "start_distribution": description,
        "share_monotone_within_0.1_nats": float((barrier <= 0.1).mean()),
        "barrier_nats": quantiles(barrier), "largest_barrier_nats": float(barrier.max()),
        "share_with_barrier_above_1_nat": float((barrier > 1.0).mean()),
        "start_loss": quantiles(loss[:, 0]), "end_loss_true_action": quantiles(loss[:, -1]),
        "highest_loss_on_the_line": quantiles(loss.max(axis=1)),
        "share_whose_end_is_below_start": float((loss[:, -1] < loss[:, 0]).mean()),
        "start_distance_to_nearest_row_in_active_dimensions_in_nearest_neighbour_units": quantiles(torch.cat(start_distance)),
        "start_norm_in_active_dimensions": quantiles(torch.cat(start_norm)), "end_norm_in_active_dimensions": quantiles(torch.cat(end_norm)),
        "median_loss_profile": np.median(loss, axis=0).tolist(), "mean_loss_profile": loss.mean(axis=0).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--grids", type=int, default=2000, help="validation grids for the simulation accuracy")
    parser.add_argument("--actions-per-grid", type=int, default=8, help="uniformly drawn actions per grid")
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--draws", type=int, default=8, help="noise draws per radius in the basin test")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--slice-starts", type=int, default=4, help="random starts per task for the loss slices")
    parser.add_argument("--arc3", default="arc3")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = get_device()
    seed_everything(0)
    rng = np.random.default_rng(0)
    run, unpad = load_dsl(args.arc3)
    challenges, tasks = one_step_tasks(args.tasks, 0)
    truth = load_truth()

    model = TrainedModel(args.run_dir, device)
    config = model.config
    dataset = ReplayBufferDataset(config["buffer_path"])
    train, val, info = split_dataset(dataset, config["buffer_path"], config["seed"], config["val_fraction"], config["split_dir"])
    train, val, _ = apply_holdout(train, val, config, info)
    model.build(train, info)
    for module in model.stage.modules.values():
        module.requires_grad_(False)
    space = LatentSpace.of(model)

    report = {"network": str(args.run_dir), "variational": hasattr(model.stage.modules[EMBEDDERS[0]], "mu_head"), "arguments": vars(args)}
    report["geometry"] = row_geometry(model, space)
    print(json.dumps(report["geometry"], indent=1), flush=True)
    report["simulation"] = simulation_accuracy(model, space, dataset, train, val, run, unpad, args, device, rng)
    print(json.dumps({k: v for k, v in report["simulation"].items() if not k.startswith("by_factor")}, indent=1), flush=True)
    report["loss_slices"] = {kind: loss_slices(model, space, challenges, tasks, truth, args, device, kind) for kind in ("specified", "relax_search")}
    print(json.dumps(report["loss_slices"], indent=1), flush=True)
    report["basin"] = basin_test(model, space, challenges, tasks, truth, run, unpad, args, device)
    print(json.dumps(report["basin"]["summary"], indent=1), flush=True)

    out = pathlib.Path(args.out) if args.out else pathlib.Path(args.run_dir) / "latent_geometry.json"
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
