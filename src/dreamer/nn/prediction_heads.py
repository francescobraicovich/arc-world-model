"""Heads that read the encoder's whole token sequence rather than its CLS token.

The staged predictors in `latent_space_predictors.py` all take a single pooled latent, which
is a bottleneck: everything about a 10x10 grid has to fit in one vector before
any head sees it, and a head that needs to know *where* something is cannot
recover it. These heads take `(B, 1+5+H*W, dim)` instead, so position survives
all the way to the output, and they predict in grid space -- a selection logit
per cell, a colour distribution per cell -- rather than in latent space.

**The three heads are chained.** Each returns its refined token sequence
alongside its prediction, and the next head starts from that sequence rather
than from the encoder's output again. They used to each restart from the
encoder, which meant the colour head ran its blocks over 107 tokens, emitted 12
numbers, and threw the other 107 tokens away -- a channel narrower than the CLS
token this design exists to remove. Chaining costs nothing (same blocks, same
tokens) and gives the next-state head, which an ablation shows is entirely
gated on the mask, the mask head's work rather than 100 scalars from it.

The bodies are pre-norm residual stacks, so the encoder's signal survives in the
residual stream; only the trailing LayerNorm rescales it. If a head ever
degrades under chaining, hand it `encoder_tokens + chained` rather than
`chained` before reaching for anything larger.

All three share `ConditionedTokenTransformer` and the same
`PreNormTransformerBlock` the encoders use; they differ only in what conditions
them and which tokens they read back out.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dreamer.nn.blocks import PreNormTransformerBlock


class ConditionedTokenTransformer(nn.Module):
    """Refine an encoded grid in place, conditioned on one extra token.

    The condition (an action embedding, a colour distribution, or both) becomes
    token 0, so every grid cell can attend to it and it can attend to every
    cell. The padding mask is extended to cover it -- it is never masked out.

    Args:
        dim: width of the encoder's tokens.
        condition_dim: width of the condition vector, before projection.
        depth, heads, mlp_dim, dropout: the transformer stack.
    """

    def __init__(self, dim, condition_dim, depth, heads, mlp_dim, dropout):
        super().__init__()
        self.to_condition = nn.Linear(condition_dim, dim)
        self.layers = nn.ModuleList([
            PreNormTransformerBlock(emb_dim=dim, heads=heads, mlp_dim=mlp_dim, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens, pad_mask, condition):
        """(B, T, dim) tokens -> (B, 1 + T, dim), the condition token first."""
        condition_token = self.to_condition(condition).unsqueeze(1)
        sequence = torch.cat([condition_token, tokens], dim=1)
        keep = torch.zeros(pad_mask.shape[0], 1, dtype=torch.bool, device=pad_mask.device)
        mask = torch.cat([keep, pad_mask], dim=1)
        for layer in self.layers:
            sequence = layer(sequence, src_key_padding_mask=mask)
        return self.norm(sequence)


class PointerReadout(nn.Module):
    """Next-cell colours as a mixture of "copy another cell" and "write a colour".

    Every cell attends over the current grid's cells and copies the colour of the
    one it points at, or writes a colour from a softmax, mixing the two with a
    gate of its own. A flip or a rotation is then a matter of pointing at the
    mirrored cell, which plain colour logits can only express by reconstructing
    that cell's colour through several attention layers -- the routing step the
    laptop study found no model learned. This is the pointer-generator readout
    (See et al., 2017) applied per cell.

    Returns log-probabilities over the grid vocabulary, which grid_cross_entropy
    and every argmax downstream treat exactly like logits.
    """

    def __init__(self, dim, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.to_colour = nn.Linear(dim, vocab_size)
        self.to_gate = nn.Linear(dim, 1)

    def forward(self, cells, grid, cell_pad):
        rows = grid.shape[0]
        source = F.one_hot((grid.reshape(rows, -1) + 1).clamp(min=0), self.vocab_size).to(cells.dtype)
        scores = self.query(cells) @ self.key(cells).transpose(1, 2) / cells.shape[-1] ** 0.5
        scores = scores.masked_fill(cell_pad.unsqueeze(1), float("-inf")).float()
        copy = scores.softmax(-1) @ source.float()
        write = self.to_colour(cells).float().softmax(-1)
        gate = self.to_gate(cells).float().sigmoid()
        return (gate * copy + (1 - gate) * write).clamp(min=1e-9).log()


class ColourHead(nn.Module):
    """Which colour the colour function picks out of this grid.

    Two readouts, summed as logits:

    * a **direct** one off the condition token, which has attended over every
      cell. It can name a colour whatever the grid holds, which is what a
      constant colour function needs.
    * a **pointer** one: a score per cell, which that cell adds to the colour it
      holds. "The least common colour" is a statement about the cells, not
      about a pooled summary of them, and reading it off one token is the last
      place this design still pools -- in the one head whose errors reach
      everything downstream, since the mask is conditioned on it.

    The pointer's projection starts at zero, so the head begins as the
    single-token readout it replaces and has to earn the rest.
    """

    def __init__(self, dim, action_embed_dim, num_colors, num_prefix_tokens,
                 depth, heads, mlp_dim, dropout):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens
        self.num_colors = num_colors
        self.body = ConditionedTokenTransformer(dim, action_embed_dim, depth, heads, mlp_dim, dropout)
        self.to_color = nn.Linear(dim, num_colors)
        self.to_vote = nn.Linear(dim, 1)
        nn.init.zeros_(self.to_vote.weight)
        nn.init.zeros_(self.to_vote.bias)

    def forward(self, tokens, pad_mask, action_embedding, grid):
        sequence = self.body(tokens, pad_mask, action_embedding)
        cells = sequence[:, 1 + self.num_prefix_tokens:]
        # True = padding, for the grid cells only.
        cell_pad = pad_mask[:, self.num_prefix_tokens:]

        rows = grid.shape[0]
        # A padded cell holds no colour, so its vote is zeroed rather than
        # landing on colour 0 -- which is a real colour here, unlike in the grid
        # vocabulary, where class 0 means padding.
        votes = self.to_vote(cells).squeeze(-1).masked_fill(cell_pad, 0.0)
        colors = grid.reshape(rows, -1).clamp(min=0)
        pointer = torch.zeros(rows, self.num_colors, dtype=votes.dtype, device=votes.device)
        pointer.scatter_add_(1, colors, votes)
        # Divide by the cell count so a large grid does not shout down a small one.
        pointer = pointer / (~cell_pad).sum(1, keepdim=True).clamp(min=1)

        return self.to_color(sequence[:, 0]) + pointer, sequence[:, 1:]


class MaskHead(nn.Module):
    """One selection logit per cell, given the predicted colour and the selection function.

    The output is the mask itself, not an encoding of it, so it can be trained
    against the true mask with binary cross-entropy and read by a human.
    """

    def __init__(self, dim, action_embed_dim, num_colors, num_prefix_tokens,
                 depth, heads, mlp_dim, dropout):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens
        self.body = ConditionedTokenTransformer(
            dim, num_colors + action_embed_dim, depth, heads, mlp_dim, dropout)
        self.to_mask = nn.Linear(dim, 1)

    def forward(self, tokens, pad_mask, color_probabilities, action_embedding):
        condition = torch.cat([color_probabilities, action_embedding], dim=-1)
        sequence = self.body(tokens, pad_mask, condition)
        # Drop the condition token and the encoder's CLS and metadata tokens:
        # what is left lines up cell for cell with the grid.
        cells = sequence[:, 1 + self.num_prefix_tokens:]
        return self.to_mask(cells).squeeze(-1), sequence[:, 1:]


class NextStateHead(nn.Module):
    """Colour logits per cell for the next grid, given the colour, the mask and the transform.

    The predicted mask is added to the cell tokens rather than summarised into
    one conditioning vector: it is spatially aligned with the grid, so keeping
    that alignment is the whole point of working in tokens.

    **The input grid is wired to the output.** About 69% of cells are unchanged,
    and the head was spending its capacity relearning that: measured on a
    trained checkpoint, 2.3% of the cells whose right answer is the input colour
    came out wrong, which is 1.6pp of cell accuracy. `copy_strength` scales a
    one-hot of the input colour straight into the logits, so copying is one
    parameter rather than three transformer blocks' worth of work, and the
    blocks are freed for the 31% that move. It starts at zero: the head begins
    where it was and learns how far to trust the input.
    """

    def __init__(self, dim, action_embed_dim, num_colors, vocab_size, num_prefix_tokens,
                 depth, heads, mlp_dim, dropout, pointer=False):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens
        self.vocab_size = vocab_size
        self.pointer = PointerReadout(dim, vocab_size) if pointer else None
        self.to_mask_token = nn.Linear(1, dim)
        self.body = ConditionedTokenTransformer(
            dim, num_colors + action_embed_dim, depth, heads, mlp_dim, dropout)
        self.to_grid = nn.Linear(dim, vocab_size)
        self.copy_strength = nn.Parameter(torch.zeros(()))

    def forward(self, tokens, pad_mask, color_probabilities, mask_probabilities,
                action_embedding, grid):
        prefix = tokens[:, :self.num_prefix_tokens]
        cells = tokens[:, self.num_prefix_tokens:] + self.to_mask_token(mask_probabilities.unsqueeze(-1))
        condition = torch.cat([color_probabilities, action_embedding], dim=-1)
        sequence = self.body(torch.cat([prefix, cells], dim=1), pad_mask, condition)
        if self.pointer is not None:
            return self.pointer(sequence[:, 1 + self.num_prefix_tokens:], grid,
                                pad_mask[:, self.num_prefix_tokens:])
        logits = self.to_grid(sequence[:, 1 + self.num_prefix_tokens:])

        # Class c + 1 means colour c and class 0 means padding, matching
        # grid_cross_entropy and the encoder's padding_idx.
        rows = grid.shape[0]
        copy = F.one_hot((grid.reshape(rows, -1) + 1).clamp(min=0), self.vocab_size)
        return logits + self.copy_strength * copy.to(logits.dtype)


class FlatNextStateHead(nn.Module):
    """The next grid straight from the action, with no colour or mask in between.

    The ablation the chain needs: the same encoder tokens, the same three action
    embeddings (concatenated into one condition token), the same copy path, and
    as many blocks as the chain's three heads have between them -- but no head
    is told what the colour or the mask should be. If this matches the chain,
    supervising the DSL's intermediate variables buys nothing; if it falls
    behind on held-out action triples, that supervision is what lets the model
    compose.
    """

    def __init__(self, dim, condition_dim, vocab_size, num_prefix_tokens,
                 depth, heads, mlp_dim, dropout, pointer=False):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens
        self.vocab_size = vocab_size
        self.pointer = PointerReadout(dim, vocab_size) if pointer else None
        self.body = ConditionedTokenTransformer(dim, condition_dim, depth, heads, mlp_dim, dropout)
        self.to_grid = nn.Linear(dim, vocab_size)
        self.copy_strength = nn.Parameter(torch.zeros(()))

    def forward(self, tokens, pad_mask, action_embedding, grid):
        sequence = self.body(tokens, pad_mask, action_embedding)
        if self.pointer is not None:
            return self.pointer(sequence[:, 1 + self.num_prefix_tokens:], grid,
                                pad_mask[:, self.num_prefix_tokens:])
        logits = self.to_grid(sequence[:, 1 + self.num_prefix_tokens:])
        rows = grid.shape[0]
        copy = F.one_hot((grid.reshape(rows, -1) + 1).clamp(min=0), self.vocab_size)
        return logits + self.copy_strength * copy.to(logits.dtype)


ColorHead = ColourHead


class RewardHead(nn.Module):
    """The reward of a step, read from the grid before it, the predicted grid after it and the target.

    The reward (arc3 `reward.py`) compares the grids before and after the action with the target, cell by cell, so
    the three are added per cell: the encoder's token of the current grid, a projection of the predicted next grid's
    colour probabilities (soft, so the prediction stays differentiable in the action), and the target's token. A
    summary token in front reads the cells through `depth` blocks and is mapped to one number, the reward in units
    of `std` around `mean` (the training split's statistics, stored with the weights).

    Args:
        dim: width of the encoder's tokens.
        vocab_size: classes of the next-state logits (class 0 is padding, class c + 1 colour c).
        num_prefix_tokens: tokens before the grid cells in the encoder's sequences.
        depth, heads, mlp_dim, dropout: the transformer stack.
    """

    def __init__(self, dim, vocab_size, num_prefix_tokens, depth, heads, mlp_dim, dropout):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens
        self.from_next_grid = nn.Linear(vocab_size, dim)
        self.summary = nn.Parameter(torch.zeros(1, 1, dim))
        self.layers = nn.ModuleList([
            PreNormTransformerBlock(emb_dim=dim, heads=heads, mlp_dim=mlp_dim, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.to_reward = nn.Linear(dim, 1)
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("std", torch.ones(()))

    def forward(self, state_tokens, next_grid_probabilities, target_tokens, pad_mask):
        """(B, prefix + cells, dim) tokens of the current grid and of the target, (B, cells, vocab) probabilities of
        the predicted next grid, and the (B, cells) mask of cells that are padding in both -> (B,) normalised reward."""
        prefix = self.num_prefix_tokens
        cells = state_tokens[:, prefix:] + self.from_next_grid(next_grid_probabilities) + target_tokens[:, prefix:]
        sequence = torch.cat([self.summary.expand(len(cells), -1, -1), cells], dim=1)
        keep = torch.zeros(len(cells), 1, dtype=torch.bool, device=pad_mask.device)
        mask = torch.cat([keep, pad_mask], dim=1)
        for layer in self.layers:
            sequence = layer(sequence, src_key_padding_mask=mask)
        return self.to_reward(self.norm(sequence[:, 0])).squeeze(-1)
