"""Running a trained network on actions that are not one-hot: soft mixtures and free latent vectors."""
import torch
import torch.nn.functional as F

from src.dreamer.actions import NUM_C, NUM_S, NUM_T
from src.dreamer.data.metadata import grid_metadata

SIZES = (NUM_C, NUM_S, NUM_T)  # colour functions, selection functions, transforms


def soft_predict(model, state, soft):
    """Next-grid logits for `state` rows under soft actions `soft` = (pi_c, pi_s, pi_t), each (B, n)."""
    stage = model.stage
    names = {"color": 0, "selection": 1, "transform": 2}
    original = stage.embed_action

    def embed_action(which, batch):
        embedder = stage.modules[{"color": "colour_embedder", "selection": "selection_embedder", "transform": "transform_embedder"}[which]]
        return embedder(soft[names[which]])

    stage.embed_action = embed_action
    try:
        batch = {"state": state, **grid_metadata(state)}
        return stage.predict(batch)["next_state_logits"]
    finally:
        stage.embed_action = original


def latent_predict(model, state, zs):
    """Next-grid logits when the three action inputs are given directly as latent vectors (B, 32)."""
    stage = model.stage
    names = {"color": 0, "selection": 1, "transform": 2}
    original = stage.embed_action
    stage.embed_action = lambda which, batch: zs[names[which]]
    try:
        batch = {"state": state, **grid_metadata(state)}
        return stage.predict(batch)["next_state_logits"]
    finally:
        stage.embed_action = original


def row_means(model):
    """The latent each real action row stands for: the mean of its Gaussian, or the row itself."""
    out = []
    for name in ("colour_embedder", "selection_embedder", "transform_embedder"):
        embedder = model.stage.modules[name]
        with torch.no_grad():
            out.append(embedder.mu_head(embedder.weight) if hasattr(embedder, "mu_head") else embedder.weight)
    return out


def grid_ce(logits, target):
    """Cross-entropy of (B, 10, 10, 12) logits to (B, 10, 10) grids, summed over real cells, per row."""
    classes = (target.long() + 1).clamp(min=0)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), classes.reshape(-1), ignore_index=0, reduction="none")
    return ce.view(len(target), -1).sum(1)
