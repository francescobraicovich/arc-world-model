"""The differentiable rollout of joint planning: equal to the ordinary rollout on one-hot grids, and differentiable.

Small randomly initialised networks on CPU; no buffer or trained checkpoint is needed.
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("DREAMER_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.dreamer.config import load_config  # noqa: E402
from src.dreamer.search import joint_planning  # noqa: E402
from src.dreamer.search.interpreter import NUM_ACTIONS  # noqa: E402
from src.dreamer.search.relax import latent_predict, row_means  # noqa: E402
from src.dreamer.stages import STAGES  # noqa: E402
from src.dreamer.stages.world_model import predicted_next_state  # noqa: E402

CPU = torch.device("cpu")


def small_model(arm, vae):
    """A randomly initialised small network of the given arm, with the zero-initialised parts made non-zero."""
    torch.manual_seed(0)
    config = load_config(REPO / "configs" / "laptop_scale" / f"{arm}.yaml")
    config["checkpoint_dir"] = "runs/unused"
    if vae:
        config["action_vae"] = {"enabled": True, "kl_weight": 0.02, "warmup_steps": 0, "logvar_init": -4.0}
    padded = torch.zeros(4, 10, 10, dtype=torch.long)
    subset = SimpleNamespace(dataset=SimpleNamespace(data={"state": padded, "next_state": padded, "selection_mask": padded}))
    stage = STAGES[config["stage"]](config, CPU, subset, {})
    stage.training = False
    for module in stage.modules.values():
        module.eval()
    stage.modules["next_state_head"].copy_strength.data.fill_(1.5)
    if "color_head" in stage.modules:
        torch.nn.init.normal_(stage.modules["color_head"].to_vote.weight, std=0.5)
    for module in stage.modules.values():
        module.requires_grad_(False)
    return SimpleNamespace(stage=stage, device=CPU)


def puzzle_grids(count=3):
    grids = torch.randint(0, 10, (count, 10, 10))
    grids[:, 7:, :] = -1
    grids[:, :, 8:] = -1
    return grids


def random_latents(model, steps, rows):
    d = row_means(model)[0].shape[1]
    return [[torch.randn(rows, d) for _ in range(3)] for _ in range(steps)]


@pytest.mark.parametrize("arm,vae", [("chain", False), ("flat", False), ("chain", True), ("flat", True)])
def test_the_differentiable_rollout_matches_the_hard_rollout_on_one_hot_grids(arm, vae):
    model = small_model(arm, vae)
    grids = puzzle_grids()
    latents = random_latents(model, 3, len(grids))
    # The ordinary rollout: argmax grid fed back into the encoder, as relax.latent_predict does.
    state, expected = grids, []
    for step in latents:
        logits = latent_predict(model, state, step)
        expected.append(logits)
        state = predicted_next_state(logits, state).view(-1, 10, 10)
    # After the first step a soft grid is no longer one-hot, so only the two modes that feed back argmax grids apply.
    for mode in ("hard", "straight_through"):
        logits, probabilities = joint_planning.rollout(model.stage, grids, latents, mode)
        for got, want in zip(logits, expected):
            assert torch.allclose(got, want, atol=1e-5)
        assert torch.equal(probabilities[-1].argmax(-1) - 1, state)


def test_a_one_hot_soft_grid_gives_the_encoders_lookup():
    model = small_model("chain", False)
    grids = puzzle_grids()
    latents = random_latents(model, 1, len(grids))[0]
    got = joint_planning.step_logits(model.stage, F.one_hot(grids + 1, 12).float(), latents)
    assert torch.allclose(got, latent_predict(model, grids, latents), atol=1e-5)


@pytest.mark.parametrize("arm", ["chain", "flat"])
@pytest.mark.parametrize("mode", ["soft", "straight_through"])
def test_gradients_reach_every_step_and_every_factor(arm, mode):
    model = small_model(arm, False)
    grids = puzzle_grids()
    latents = [[t.requires_grad_(True) for t in step] for step in random_latents(model, 3, len(grids))]
    logits, _ = joint_planning.rollout(model.stage, grids, latents, mode)
    logits[-1].logsumexp(-1).sum().backward()
    for step in latents:
        for t in step:
            assert t.grad is not None and t.grad.abs().sum() > 0


def test_a_soft_grid_is_a_distribution_and_keeps_the_padding():
    model = small_model("chain", False)
    grids = puzzle_grids()
    _, probabilities = joint_planning.rollout(model.stage, grids, random_latents(model, 2, len(grids)), "soft")
    final = probabilities[-1]
    assert torch.allclose(final.sum(-1), torch.ones(final.shape[:-1]), atol=1e-5)
    assert torch.equal(final.argmax(-1) == 0, grids == -1)


def test_optimisation_lowers_the_loss_and_snapping_returns_real_actions():
    model = small_model("chain", False)
    inputs = puzzle_grids()
    goal = predicted_next_state(latent_predict(model, inputs, random_latents(model, 1, 3)[0]), inputs).view(-1, 10, 10)
    theta, first, last = joint_planning.optimise(model, inputs, goal, 2, restarts=4, iterations=15, lr=0.1, mode="soft",
                                                 sharpness=0.1, generator=torch.Generator().manual_seed(0))
    assert [t.shape[:2] for t in theta] == [(4, 2)] * 3
    assert last.mean() < first.mean()
    snapped = joint_planning.snap(theta, row_means(model), nearest=3, neighbours=5)
    programs = joint_planning.candidate_programs(snapped, per_restart=10)
    assert programs and all(len(p) == 2 and all(0 <= a < NUM_ACTIONS for a in p) for p in programs)


def test_a_warm_start_begins_at_the_greedy_program():
    model = small_model("flat", False)
    inputs = puzzle_grids()
    goal = predicted_next_state(latent_predict(model, inputs, random_latents(model, 1, 3)[0]), inputs).view(-1, 10, 10)
    puzzle = {"inputs": inputs, "outputs": goal}
    rows = row_means(model)
    generator = torch.Generator().manual_seed(0)
    warm = joint_planning.greedy_start(model, rows, puzzle, 2, restarts=3, iterations=5, lr=0.1, mode="soft", nearest=3, generator=generator)
    assert len(warm) == 2 and all(len(step) == 3 for step in warm)
    starts = joint_planning.initial_latents(model, 6, 2, generator, warm, warm_restarts=3)
    for f in range(3):
        assert torch.equal(starts[f][0, 0], warm[0][f]) and torch.equal(starts[f][0, 1], warm[1][f])
        assert not torch.equal(starts[f][1, 0], warm[0][f]) and not torch.equal(starts[f][4, 0], warm[0][f])
