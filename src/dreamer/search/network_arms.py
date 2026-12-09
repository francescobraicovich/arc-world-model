"""The network's arms of question B (arc3 docs/project/plan.md 7.5): orderings of the actions at a search node.

Each arm turns the nodes of one iteration into one ordering of the 2,070 actions per node; the tree's interpreter then
runs each ordering until it has K distinct useful children (`tree.ordered_expander`). The tree stores true rewards only.

* B, `gradient`: from R starting latents per node (draws of the prior N(0, I), the latent the variational embedding
  is trained towards), S Adam steps on the three action latents that maximise the reward head's prediction summed over
  the three examples; every end point ranks all real actions by the log-density of its latent under each action's
  Gaussian (per factor, summed); the restarts are merged best first by their final objective, one candidate from each
  in turn (`proposals.interleave`).
* the closed-form control: the same with the objective replaced by the cross-entropy of the predicted next grid to the
  example output (the stand-in an earlier search used; `decisions.md` point 1).
* C, `scored`: every action run as a hard action through the network in one batch, ordered by the predicted reward
  summed over the examples. No gradient.

Speed. The grid encoder and the target's encoding do not depend on the action, so each node's grids are encoded once
per iteration and each puzzle's targets once; only the colour, mask and next-grid heads and the reward head run per
gradient step. `scored_rewards` and `gradient_latents` agree with `WorldModelStage.predict` (tests/test_network_arms.py).

Passes, counted as in proposals.py: one network forward over one grid is 1 pass (the encodings included), a gradient
step 3 passes per grid.
"""
from __future__ import annotations

import pathlib
import types
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.dreamer.search import tree
from src.dreamer.search.proposals import FORWARD_EQUIVALENTS_PER_STEP, rank_actions
from src.dreamer.search.relax import grid_ce, row_means
from src.dreamer.stages.world_model import WorldModelStage

OBJECTIVES = ("reward", "cross_entropy")


@dataclass(frozen=True)
class GradientSettings:
    restarts: int = 8
    steps: int = 10
    learning_rate: float = 0.1
    objective: str = "reward"

    def __post_init__(self):
        assert self.objective in OBJECTIVES and self.restarts >= 1 and self.steps >= 1


def pad10(grid) -> torch.Tensor:
    out = torch.full((10, 10), -1, dtype=torch.long)
    grid = torch.tensor(np.array(grid, dtype=np.int64))
    out[:grid.shape[0], :grid.shape[1]] = grid
    return out


class _Stub:
    """Enough of a training subset for `WorldModelStage.setup`: one padded row, no rewards (the reward statistics come
    from the checkpoint, where they are buffers of the reward head)."""

    def __init__(self):
        grid = torch.full((1, 10, 10), -1, dtype=torch.int8)
        grid[0, :2, :2] = 0
        self.dataset = types.SimpleNamespace(data={"state": grid, "next_state": grid.clone(), "selection_mask": grid.clone()})


def load_search_model(run_dir, device, checkpoint=None):
    """A trained world model with a reward head, built without its training data and frozen."""
    from src.dreamer.config import load_config
    run_dir = pathlib.Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    config["checkpoint_dir"] = str(run_dir)
    stage = WorldModelStage(config, device, _Stub(), None)
    state = torch.load(run_dir / (checkpoint or stage.checkpoint_name), map_location=device, weights_only=False)
    for name, module in stage.modules.items():
        module.load_state_dict(state[name])
        module.eval()
        module.requires_grad_(False)
    stage.training = False
    return Scorer(stage, device)


class Scorer:
    """The network's reading of a puzzle's nodes."""

    def __init__(self, stage, device):
        self.stage, self.device = stage, device
        self.model = types.SimpleNamespace(stage=stage, device=device)        # what proposals.rank_actions reads
        self.prefix = stage.modules["state_encoder"].num_prefix_tokens
        self.rows = [r.float() for r in row_means(self.model)]                 # each action row's latent (the mean)
        self.targets = None

    # ---- encodings ----------------------------------------------------------------------------------------- #
    def encode(self, grids: torch.Tensor):
        """(N, 10, 10) padded grids -> encoder tokens and padding mask."""
        with torch.no_grad():
            return self.stage.modules["state_encoder"](grids.to(self.device), return_tokens=True)

    def set_outputs(self, outputs: Sequence[np.ndarray]):
        """Encode a puzzle's example outputs once: the targets of the reward head."""
        grids = torch.stack([pad10(o) for o in outputs]).to(self.device)
        with torch.no_grad():
            tokens, pad = self.encode(grids)
            tokens = self.stage.modules["target_block"](tokens, src_key_padding_mask=pad)
        self.targets = {"grids": grids, "tokens": tokens, "pad": pad}

    # ---- the action-dependent part ------------------------------------------------------------------------- #
    def heads(self, tokens, pad, state, latents, target_tokens, target_pad, reward=True):
        """Next-grid logits (and the normalised reward) for latents (colour, selection, transform), each (B, d)."""
        modules = self.stage.modules
        rows = state.shape[0]
        color_logits, refined = modules["color_head"](tokens, pad, latents[0], state)
        colour = color_logits.softmax(dim=1)
        mask_logits, refined = modules["mask_head"](refined, pad, colour, latents[1])
        logits = modules["next_state_head"](refined, pad, colour, mask_logits.sigmoid(), latents[2], state)
        logits = logits.view(rows, 10, 10, -1)
        if not reward:
            return logits, None
        padded = pad[:, self.prefix:]
        flat = logits.reshape(rows, 100, -1)
        probabilities = torch.cat([torch.zeros_like(flat[..., :1]), flat[..., 1:].float().softmax(dim=-1)], dim=-1)
        padding = F.one_hot(torch.zeros_like(padded, dtype=torch.long), probabilities.shape[-1]).to(probabilities.dtype)
        probabilities = torch.where(padded.unsqueeze(-1), padding, probabilities)
        value = modules["reward_head"](tokens, probabilities.to(tokens.dtype), target_tokens,
                                       padded & target_pad[:, self.prefix:])
        return logits, value

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    # ---- C: score every action ----------------------------------------------------------------------------- #
    def scored_rewards(self, node_grids: List[List[np.ndarray]], actions=None, chunk=3 * 2070):
        """Predicted normalised reward summed over the examples, for every node and action: (nodes, actions)."""
        from src.dreamer.search.interpreter import ACTIONS
        actions = ACTIONS if actions is None else ACTIONS[torch.as_tensor(actions)]
        examples = len(node_grids[0])
        states = torch.stack([pad10(g) for grids in node_grids for g in grids]).to(self.device)
        out = torch.empty(len(node_grids), len(actions))
        with torch.no_grad(), self._autocast():
            tokens, pad = self.encode(states)
            per = max(1, chunk // examples)
            for node in range(len(node_grids)):
                rows = slice(node * examples, (node + 1) * examples)
                for first in range(0, len(actions), per):
                    picked = actions[first:first + per].to(self.device)
                    count = len(picked)
                    latents = [self.rows[f][picked[:, f]].repeat_interleave(examples, 0) for f in range(3)]
                    _, value = self.heads(tokens[rows].repeat(count, 1, 1), pad[rows].repeat(count, 1),
                                          states[rows].repeat(count, 1, 1), latents,
                                          self.targets["tokens"].repeat(count, 1, 1), self.targets["pad"].repeat(count, 1))
                    out[node, first:first + count] = value.float().view(count, examples).sum(1).cpu()
        return out

    # ---- B: gradient in the action latent ----------------------------------------------------------------- #
    def gradient_latents(self, node_grids: List[List[np.ndarray]], settings: GradientSettings, seeds):
        """End points of the gradient runs: three (nodes * restarts, d) latents and the objective of each run (lower is
        better), taken at the last step before its update."""
        examples = len(node_grids[0])
        nodes, restarts = len(node_grids), settings.restarts
        states = torch.stack([pad10(g) for grids in node_grids for g in grids]).to(self.device)
        with torch.no_grad(), self._autocast():
            tokens, pad = self.encode(states)
        # Rows ordered node, restart, example.
        index = (torch.arange(nodes)[:, None, None] * examples
                 + torch.arange(examples)[None, None, :]).expand(nodes, restarts, examples).reshape(-1).to(self.device)
        tokens, pad, grid = tokens[index], pad[index], states[index]
        target_tokens = self.targets["tokens"].repeat(nodes * restarts, 1, 1)
        target_pad = self.targets["pad"].repeat(nodes * restarts, 1)
        target_grids = self.targets["grids"].repeat(nodes * restarts, 1, 1)
        starts = []
        for f, rows in enumerate(self.rows):
            draws = [torch.randn(restarts, rows.shape[1], generator=torch.Generator().manual_seed(seed_int(s, f)))
                     for s in seeds]
            starts.append(torch.cat(draws).to(self.device).requires_grad_(True))
        optimiser = torch.optim.Adam(starts, lr=settings.learning_rate)
        losses = None
        for _ in range(settings.steps):
            latents = [z.repeat_interleave(examples, 0) for z in starts]
            with self._autocast():
                logits, value = self.heads(tokens, pad, grid, latents, target_tokens, target_pad,
                                           reward=settings.objective == "reward")
            if settings.objective == "reward":
                loss = -value.float().view(nodes * restarts, examples).sum(1)
            else:
                loss = grid_ce(logits, target_grids).view(nodes * restarts, examples).sum(1)
            optimiser.zero_grad()
            loss.sum().backward()
            optimiser.step()
            losses = loss.detach()
        return [z.detach() for z in starts], losses.view(nodes, restarts)

    def gradient_orders(self, node_grids, settings: GradientSettings, seeds):
        """Per node: an ordering of every action (restarts merged best first) and each restart's top action."""
        latents, losses = self.gradient_latents(node_grids, settings, seeds)
        nodes, restarts = losses.shape
        best_first = losses.argsort(dim=1, stable=True) + restarts * torch.arange(nodes, device=losses.device)[:, None]
        ranked = rank_actions(self.model, [z[best_first.reshape(-1)] for z in latents], "gaussian").cpu()
        ranked = ranked.view(nodes, restarts, -1).numpy()
        orders = [merge_rankings(ranked[i]) for i in range(nodes)]
        firsts = [ranked[i, :, 0].tolist() for i in range(nodes)]
        return orders, firsts


def merge_rankings(ranked: np.ndarray) -> np.ndarray:
    """`proposals.interleave(ranked, all)` in numpy: the best candidate of every restart, then every second one, and
    so on, repeats dropped. `ranked` is (restarts, actions), best restart first."""
    flat = ranked.T.reshape(-1)
    _, first = np.unique(flat, return_index=True)
    return flat[np.sort(first)]


def seed_int(seed: Sequence[int], factor: int) -> int:
    import hashlib
    text = ",".join(str(int(s)) for s in seed) + f":{factor}"
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=7).digest(), "little")


def synchronise(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def gradient_order_of(scorer: Scorer, puzzle_seed, settings: GradientSettings):
    """`order_of` for `tree.ordered_expander`: arm B (or the control, by the objective)."""
    def order_of(keys, costs):
        grids = [tree.decode(k) for k in keys]
        orders, _ = scorer.gradient_orders(grids, settings, [tree.node_seed(puzzle_seed, k) for k in keys])
        synchronise(scorer.device)
        costs.network_passes += FORWARD_EQUIVALENTS_PER_STEP * settings.steps * settings.restarts * len(grids[0]) * len(keys)
        return orders
    return order_of


def scored_order_of(scorer: Scorer):
    """`order_of` for `tree.ordered_expander`: arm C."""
    def order_of(keys, costs):
        grids = [tree.decode(k) for k in keys]
        rewards = scorer.scored_rewards(grids)
        synchronise(scorer.device)
        costs.network_passes += rewards.shape[1] * len(grids[0]) * len(keys)
        return [torch.argsort(-r, stable=True).numpy() for r in rewards]
    return order_of
