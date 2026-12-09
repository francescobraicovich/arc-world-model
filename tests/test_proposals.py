"""Fast CPU checks of the action proposals (src/dreamer/search/proposals.py) on a tiny random network."""
import itertools
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("DREAMER_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.dreamer.nn.action_embed import ActionEmbedder, VAEActionEmbedder  # noqa: E402
from src.dreamer.search.interpreter import ACTIONS, NUM_ACTIONS  # noqa: E402
from src.dreamer.search.proposals import (LIST_LENGTH, Settings, chance_recall, interleave,  # noqa: E402
                                          objective_loss, propose_actions, rank_actions, score_actions,
                                          search_latents, start_points)
from src.dreamer.search.relax import SIZES, row_means  # noqa: E402

DIM = 8


class TinyStage:
    """The interface the proposals use: modules, embed_action and predict, with a random linear readout."""

    def __init__(self, variational):
        kind = VAEActionEmbedder if variational else ActionEmbedder
        self.modules = {"colour_embedder": kind(SIZES[0], DIM), "selection_embedder": kind(SIZES[1], DIM),
                        "transform_embedder": kind(SIZES[2], DIM), "readout": nn.Linear(100 + 3 * DIM, 100 * 12)}

    def embed_action(self, which, batch):
        name, field, size = {"color": ("colour_embedder", "action_colour", SIZES[0]),
                             "selection": ("selection_embedder", "action_selection", SIZES[1]),
                             "transform": ("transform_embedder", "action_transform", SIZES[2])}[which]
        return self.modules[name](F.one_hot(batch[field], size).float())

    def predict(self, batch):
        state = batch["state"].float().view(len(batch["state"]), -1)
        parts = [self.embed_action(which, batch) for which in ("color", "selection", "transform")]
        logits = self.modules["readout"](torch.cat([state, *parts], dim=1))
        return {"next_state_logits": logits.view(-1, 10, 10, 12)}


def tiny_model(variational):
    torch.manual_seed(0)
    model = SimpleNamespace(stage=TinyStage(variational), device=torch.device("cpu"))
    for module in model.stage.modules.values():
        module.eval().requires_grad_(False)
    return model


def task(examples=2):
    states = torch.randint(0, 10, (examples, 10, 10))
    return states, torch.randint(0, 10, (examples, 10, 10))


def test_chance_recall_matches_enumeration():
    total = 8
    for fitting, k in itertools.product(range(total + 1), range(1, total + 1)):
        subsets = list(itertools.combinations(range(total), k))
        hits = sum(any(a < fitting for a in subset) for subset in subsets)
        assert chance_recall([fitting], k, total) == pytest.approx(hits / len(subsets))
    assert chance_recall([0, NUM_ACTIONS], 8) == pytest.approx(0.5)
    assert chance_recall([3], 1) == pytest.approx(3 / NUM_ACTIONS)


@pytest.mark.parametrize("variational,snapping", [(False, "euclidean"), (True, "euclidean"), (True, "gaussian")])
def test_snapping_ranks_the_action_at_the_end_point_first_and_ranks_all_actions(variational, snapping):
    model = tiny_model(variational)
    rows = row_means(model)
    wanted = [0, 777, NUM_ACTIONS - 1]
    latents = [torch.stack([rows[f][int(ACTIONS[a][f])] for a in wanted]) for f in range(3)]
    ranking = rank_actions(model, latents, snapping)
    assert ranking.shape == (3, NUM_ACTIONS)
    assert ranking[:, 0].tolist() == wanted
    assert all(sorted(row.tolist()) == list(range(NUM_ACTIONS)) for row in ranking)


def test_interleave_puts_every_restarts_best_first_and_drops_repeats():
    rankings = torch.tensor([[5, 1, 2], [7, 5, 3]])
    assert interleave(rankings, 10) == [5, 7, 1, 2, 3]
    assert interleave(rankings, 3) == [5, 7, 1]


def test_matched_cells_counts_expected_correct_real_cells():
    targets = torch.randint(0, 10, (2, 10, 10))
    targets[:, 5:] = -1                                    # padding is never scored
    logits = torch.zeros(2, 10, 10, 12)
    logits[..., 1:].scatter_(-1, targets.clamp(min=0).unsqueeze(-1), 50.0)
    assert objective_loss(logits, targets, "matched_cells", 2).item() == pytest.approx(-100.0, abs=1e-3)
    uniform = objective_loss(torch.zeros(2, 10, 10, 12), targets, "matched_cells", 2).item()
    assert uniform == pytest.approx(-100.0 / 11, abs=1e-3)


def test_starting_points_have_the_stated_shape_and_distribution():
    for variational in (False, True):
        model = tiny_model(variational)
        rows = row_means(model)
        for start in ("centroid", "diverse"):
            points = start_points(model, start, 64, torch.Generator().manual_seed(0))
            assert [tuple(p.shape) for p in points] == [(64, DIM)] * 3
            assert all(len({tuple(row) for row in p.tolist()}) == 64 for p in points)
        prior = start_points(model, "diverse", 4000, torch.Generator().manual_seed(1))[0]
        centroid = start_points(model, "centroid", 64, torch.Generator().manual_seed(1))[0]
        assert (centroid - rows[0].mean(0)).abs().max() < 0.5
        if variational:
            assert prior.mean().abs() < 0.05 and prior.std() == pytest.approx(1.0, abs=0.05)


def test_a_run_to_30_steps_passes_through_its_10_step_end_point():
    model = tiny_model(False)
    states, targets = task()
    both = search_latents(model, states, targets, "diverse", "cross_entropy", 3, (10, 30), 0.05, torch.Generator().manual_seed(2))
    short = search_latents(model, states, targets, "diverse", "cross_entropy", 3, (10,), 0.05, torch.Generator().manual_seed(2))
    assert all(torch.allclose(a, b) for a, b in zip(both[10]["latents"], short[10]["latents"]))
    assert both[30]["losses"].mean() < both[10]["losses"].mean()


def test_rescoring_orders_candidates_by_their_hard_action_loss():
    model = tiny_model(False)
    states, targets = task()
    actions = [3, 1000, 17, NUM_ACTIONS - 1]
    losses = score_actions(model, states, targets, torch.tensor(actions), "cross_entropy")
    for action, loss in zip(actions, losses.tolist()):
        alone = score_actions(model, states, targets, torch.tensor([action]), "cross_entropy")
        assert loss == pytest.approx(alone.item(), rel=1e-4)


@pytest.mark.parametrize("variational", [False, True])
@pytest.mark.parametrize("settings", [
    Settings(start="centroid", steps=3, restarts=2),
    Settings(start="diverse", objective="matched_cells", steps=3, restarts=3, rescore=100),
    Settings(start="diverse", snapping="gaussian", steps=3, restarts=2, rescore=250),
])
def test_proposals_are_valid_distinct_actions(variational, settings):
    if settings.snapping == "gaussian" and not variational:
        pytest.skip("gaussian snapping is for variational networks")
    model = tiny_model(variational)
    states, targets = task(3)
    result = propose_actions(model, states, targets, settings, torch.Generator().manual_seed(0))
    actions = result["actions"]
    assert len(actions) == LIST_LENGTH == len(set(actions))
    assert all(0 <= a < NUM_ACTIONS for a in actions)
    assert result["passes"] == 3 * settings.steps * settings.restarts * 3 + settings.rescore * 3
    assert len(result["first_actions"]) == settings.restarts


def test_gaussian_snapping_refuses_a_plain_network():
    model = tiny_model(False)
    with pytest.raises(AssertionError):
        rank_actions(model, [torch.zeros(1, DIM)] * 3, "gaussian")


def test_settings_parse():
    parsed = Settings.parse("start=centroid,steps=30,restarts=16,rescore=100")
    assert (parsed.start, parsed.steps, parsed.restarts, parsed.rescore) == ("centroid", 30, 16, 100)
    assert Settings.parse("") == Settings()
