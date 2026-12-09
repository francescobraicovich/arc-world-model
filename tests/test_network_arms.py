"""The network arms of question B (src/dreamer/search/network_arms.py) on a small untrained reward-head network.

What is checked: the cached forward (grids encoded once, only the action-dependent heads per step) gives the same
reward and grid logits as `WorldModelStage.predict`; the predicted reward has a gradient in the action latent; the
gradient arm returns a full ordering of the actions per node; and a network can be loaded from a run folder without its
training data.
"""
import types

import numpy as np
import pytest
import torch

from src.dreamer.config import load_config
from src.dreamer.search import network_arms as na
from src.dreamer.search.interpreter import ACTIONS, NUM_ACTIONS
from src.dreamer.stages.world_model import WorldModelStage

CONFIG = "configs/laptop_scale/v2_reward_head.yaml"


def small_config(tmp_path):
    config = load_config(CONFIG)
    config.update(checkpoint_dir=str(tmp_path), latent_dim=32)
    config["encoder_params"] = {**config["encoder_params"], "depth": 1, "heads": 2, "mlp_dim": 64, "transformer_dim": 32}
    config["world_model"] = {key: {**value, "depth": 1, "heads": 2, "mlp_dim": 64} for key, value in config["world_model"].items()
                             if isinstance(value, dict)}
    config["reward_head"] = {"enabled": True, "depth": 1, "heads": 2, "mlp_dim": 64, "dropout": 0.0}
    for name in config["action_embedders"]:
        config["action_embedders"][name]["dropout_p"] = 0.0
    return config


@pytest.fixture(scope="module")
def scorer(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("arms")
    config = small_config(path)
    stage = WorldModelStage(config, torch.device("cpu"), na._Stub(), None)
    for module in stage.modules.values():
        module.eval()
        module.requires_grad_(False)
    stage.modules["reward_head"].mean.fill_(-5.0)
    stage.modules["reward_head"].std.fill_(40.0)
    stage.training = False
    return na.Scorer(stage, torch.device("cpu"))


def grids(seed, count, shape=(4, 5)):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 4, size=shape).astype(np.int8) for _ in range(count)]


def reference(stage, states, targets, latents=None, actions=None):
    """`WorldModelStage.predict` with the target in the batch, and latents fed in place of the embeddings."""
    batch = {"state": states, "target_state": targets}
    if actions is not None:
        batch.update(action_colour=actions[:, 0], action_selection=actions[:, 1], action_transform=actions[:, 2])
        return stage.predict(batch)
    original = stage.embed_action
    stage.embed_action = lambda which, b: latents[{"color": 0, "selection": 1, "transform": 2}[which]]
    try:
        return stage.predict(batch)
    finally:
        stage.embed_action = original


def test_cached_heads_equal_the_stage(scorer):
    inputs, outputs = grids(1, 3), grids(2, 3)
    scorer.set_outputs(outputs)
    states = torch.stack([na.pad10(g) for g in inputs])
    targets = torch.stack([na.pad10(g) for g in outputs])
    latents = [torch.randn(3, rows.shape[1]) for rows in scorer.rows]
    tokens, pad = scorer.encode(states)
    logits, value = scorer.heads(tokens, pad, states, latents, scorer.targets["tokens"], scorer.targets["pad"])
    want = reference(scorer.stage, states, targets, latents=latents)
    assert torch.allclose(logits, want["next_state_logits"], atol=1e-5)
    assert torch.allclose(value, want["reward"], atol=1e-5)


def test_scored_rewards_equal_the_stage_on_hard_actions(scorer):
    inputs, outputs = grids(3, 3), grids(4, 3)
    scorer.set_outputs(outputs)
    actions = torch.tensor([0, 17, 400, 1999, NUM_ACTIONS - 1])
    got = scorer.scored_rewards([inputs], actions=actions)
    assert got.shape == (1, 5)
    for column, action in enumerate(actions.tolist()):
        states = torch.stack([na.pad10(g) for g in inputs])
        targets = torch.stack([na.pad10(g) for g in outputs])
        out = reference(scorer.stage, states, targets, actions=ACTIONS[[action] * 3])
        assert got[0, column].item() == pytest.approx(out["reward"].sum().item(), abs=1e-4)


def test_the_reward_has_a_gradient_in_the_latent(scorer):
    inputs, outputs = grids(5, 3), grids(6, 3)
    scorer.set_outputs(outputs)
    states = torch.stack([na.pad10(g) for g in inputs])
    tokens, pad = scorer.encode(states)
    latents = [torch.randn(3, rows.shape[1], requires_grad=True) for rows in scorer.rows]
    _, value = scorer.heads(tokens, pad, states, latents, scorer.targets["tokens"], scorer.targets["pad"])
    value.sum().backward()
    assert all(z.grad is not None and float(z.grad.abs().sum()) > 0 for z in latents)


@pytest.mark.parametrize("objective", na.OBJECTIVES)
def test_gradient_orders_cover_every_action_and_are_reproducible(scorer, objective):
    scorer.set_outputs(grids(8, 3))
    nodes = [grids(9, 3), grids(10, 3, shape=(6, 3))]
    settings = na.GradientSettings(restarts=4, steps=3, objective=objective)
    first, firsts = scorer.gradient_orders(nodes, settings, [[1, 2], [3, 4]])
    again, _ = scorer.gradient_orders(nodes, settings, [[1, 2], [3, 4]])
    assert len(first) == 2 and all(sorted(order) == list(range(NUM_ACTIONS)) for order in first)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert all(len(f) == 4 for f in firsts) and all(order[0] in f for order, f in zip(first, firsts))


def test_gradient_steps_raise_the_predicted_reward(scorer):
    scorer.set_outputs(grids(11, 3))
    node = [grids(12, 3)]
    short = scorer.gradient_latents(node, na.GradientSettings(restarts=4, steps=1, learning_rate=0.1), [[5]])[1]
    long = scorer.gradient_latents(node, na.GradientSettings(restarts=4, steps=30, learning_rate=0.1), [[5]])[1]
    assert float(long.mean()) < float(short.mean())      # the loss is minus the reward


def test_load_search_model_without_data(tmp_path):
    config = small_config(tmp_path)
    torch.manual_seed(1)
    stage = WorldModelStage(config, torch.device("cpu"), na._Stub(), None)
    stage.modules["reward_head"].mean.fill_(3.0)
    torch.save({name: module.state_dict() for name, module in stage.modules.items()}, tmp_path / stage.checkpoint_name)
    import yaml
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    loaded = na.load_search_model(tmp_path, torch.device("cpu"))
    assert float(loaded.stage.modules["reward_head"].mean) == 3.0
    for name, module in stage.modules.items():
        for (key, value), (_, other) in zip(module.state_dict().items(), loaded.stage.modules[name].state_dict().items()):
            assert torch.equal(value, other), (name, key)
    assert not any(p.requires_grad for m in loaded.stage.modules.values() for p in m.parameters())


def test_merge_rankings_is_interleave():
    from src.dreamer.search.proposals import interleave
    rng = np.random.default_rng(0)
    ranked = np.stack([rng.permutation(50) for _ in range(6)])
    assert na.merge_rankings(ranked).tolist() == interleave(torch.as_tensor(ranked), 50)
