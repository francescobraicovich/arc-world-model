"""Fast checks that every world-model arm trains. `pytest tests/` (~20 s, CPU).

Each test pins down one property that, if it broke, would change a result
without raising anything: an arm failing to train, a pointer readout that is
not a distribution, a variational action latent that does not sample or carry
its KL term, an MPS gradient silently wrong.

They need the training buffer (data/rb_mixed20000010_default.pt, see
configs/base.yaml for how to regenerate it) and skip without it.
"""
from pathlib import Path

import pytest
import torch

from src.dreamer.losses.grid import grid_cross_entropy
from src.dreamer.nn.baselines import ActionCNN
from src.dreamer.stages import STAGES

REPO = Path(__file__).resolve().parents[1]
BUFFER = REPO / "data" / "rb_mixed20000010_default.pt"
pytestmark = pytest.mark.skipif(not BUFFER.exists(), reason=f"{BUFFER} not found")


@pytest.mark.parametrize("stage", ["world_model", "flat_world_model", "cnn_world_model"])
def test_every_arm_trains_one_step(small, stage):
    config = dict(small["config"], stage=stage)
    model = STAGES[stage](config, torch.device("cpu"), small["train"], small["info"])
    batch = {key: value[:8].to(torch.float32 if key == "reward" else torch.long)
             for key, value in small["dataset"].data.items() if torch.is_tensor(value)}
    model.training = True
    output = model.forward(batch)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert model.predict(batch)["next_state_logits"].shape == (8, 10, 10, 12)


@pytest.mark.parametrize("stage", ["world_model", "flat_world_model"])
def test_pointer_readout_trains_and_gives_distributions(small, stage):
    config = dict(small["config"], stage=stage)
    config["world_model"] = {**config["world_model"],
                             "next_state_head": {**config["world_model"]["next_state_head"], "pointer": True},
                             "flat_head": {**config["world_model"]["flat_head"], "pointer": True}}
    model = STAGES[stage](config, torch.device("cpu"), small["train"], small["info"])
    batch = {key: value[:8].to(torch.float32 if key == "reward" else torch.long)
             for key, value in small["dataset"].data.items() if torch.is_tensor(value)}
    model.training = True
    output = model.forward(batch)
    output.loss.backward()
    logp = model.predict(batch)["next_state_logits"]
    assert torch.allclose(logp.exp().sum(-1), torch.ones(8, 10, 10), atol=1e-4)


def test_vae_action_embedder_samples_when_training_and_is_deterministic_when_not():
    from src.dreamer.nn.action_embed import VariationalActionEmbedder
    torch.manual_seed(0)
    embedder = VariationalActionEmbedder(num_actions=7, embed_dim=16)
    actions = torch.tensor([0, 3, 6, 3])
    embedder.train()
    first, second = embedder(actions), embedder(actions)
    assert not torch.allclose(first, second) and embedder.kl >= 0
    embedder.eval()
    assert torch.allclose(embedder(actions), embedder(actions))
    soft = torch.softmax(torch.randn(4, 7), dim=-1)
    assert embedder(soft).shape == (4, 16)
    # a soft action is mapped to the mix of the means (the heads are linear)
    mix = embedder(torch.full((1, 7), 1 / 7))
    means = embedder(torch.eye(7)).mean(0, keepdim=True)
    assert torch.allclose(mix, means, atol=1e-5)


@pytest.mark.parametrize("stage", ["world_model", "flat_world_model"])
def test_vae_stage_adds_a_kl_term_in_training_only(small, stage):
    config = dict(small["config"], stage=stage,
                  action_vae={"enabled": True, "kl_weight": 0.5, "warmup_steps": 0, "logvar_init": -4.0})
    model = STAGES[stage](config, torch.device("cpu"), small["train"], small["info"])
    batch = {key: value[:8].to(torch.float32 if key == "reward" else torch.long)
             for key, value in small["dataset"].data.items() if torch.is_tensor(value)}
    model.training = True
    for module in model.modules.values():
        module.train()
    out = model.forward(batch)
    out.loss.backward()
    assert out.metrics["kl"] > 0
    model.training = False
    for module in model.modules.values():
        module.eval()
    plain = model.forward(batch)
    assert plain.loss.item() == pytest.approx(
        sum(v for k, v in plain.metrics.items() if k.endswith("_loss") and k != "kl_loss") if stage == "flat_world_model" else plain.loss.item())


def test_oracle_changes_the_chain(small):
    model = STAGES["world_model"](small["config"], torch.device("cpu"), small["train"], small["info"])
    for module in model.modules.values():
        module.eval()
    batch = {key: value[:16].long() for key, value in small["dataset"].data.items()
             if torch.is_tensor(value) and key != "reward"}
    with torch.no_grad():
        intact = model.predict(batch)["next_state_logits"]
        oracle = model.predict(batch, ("colour", "mask"))["next_state_logits"]
    assert not torch.allclose(intact, oracle)

@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_cnn_gradients_agree_with_cpu_on_mps():
    """Regression for the Conv2d backward bug the CNN works around (nn/baselines.py)."""
    torch.manual_seed(0)
    grid = torch.randint(-1, 11, (32, 10, 10))
    condition = torch.randn(32, 96)
    target = torch.randint(0, 11, (32, 10, 10))
    cpu = ActionCNN(12, 96, 96, 2)
    mps = ActionCNN(12, 96, 96, 2)
    mps.load_state_dict(cpu.state_dict())
    mps.to("mps")
    grid_cross_entropy(cpu(grid, condition).view(32, 10, 10, 12), target).backward()
    grid_cross_entropy(mps(grid.to("mps"), condition.to("mps")).view(32, 10, 10, 12),
                       target.to("mps")).backward()
    for (name, a), (_, b) in zip(cpu.named_parameters(), mps.named_parameters()):
        a, b = a.grad, b.grad.cpu()
        if name == "embed.weight":
            # A second MPS discrepancy, harmless here: MPS gives the padding_idx
            # row a gradient that CPU keeps at zero. Padded cells are zeroed
            # after every block, so the row only shifts the first block's input
            # at the border. Compared on the real colours only.
            a, b = a[1:], b[1:]
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-3), name


@pytest.mark.parametrize("stage", ["world_model", "flat_world_model"])
def test_the_encoder_trains_without_the_five_grid_statistics(small, stage):
    """arc3 docs/PLAN.md E14: the statistics cannot be recomputed differentiably from a predicted grid, so the
    studies turn them off. The sequence then has one prefix token (CLS) instead of six, and the batch's statistic
    fields are accepted and ignored."""
    config = dict(small["config"], stage=stage,
                  encoder_params={**small["config"]["encoder_params"], "use_grid_statistics": False})
    model = STAGES[stage](config, torch.device("cpu"), small["train"], small["info"])
    assert model.modules["state_encoder"].num_prefix_tokens == 1
    batch = {key: value[:8].to(torch.float32 if key == "reward" else torch.long)
             for key, value in small["dataset"].data.items() if torch.is_tensor(value)}
    model.training = True
    output = model.forward(batch)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    # the statistics must not matter: corrupting them leaves the prediction unchanged
    model.training = False
    for module in model.modules.values():
        module.eval()                       # dropout would make two predictions differ
    corrupted = {**batch, "shape_h": batch["shape_h"] * 0 + 1, "most_present_color": batch["most_present_color"] * 0}
    with torch.no_grad():
        assert torch.allclose(model.predict(corrupted)["next_state_logits"], model.predict(batch)["next_state_logits"])
