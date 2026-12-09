"""A simple reference model: a small residual CNN over the grid, told the action.

No transformer, no metadata tokens, no intermediate supervision. Each cell is
embedded by its colour, the three action embeddings are concatenated and turned
into a per-channel scale and shift (FiLM) applied in every block, and the last
layer emits colour logits per cell. A 3x3 receptive field grows by two cells per
block, so with six blocks every cell of a 10x10 grid can see every other one.

It is the baseline that answers "is any of the machinery needed?": local
convolutions plus the action are enough for transforms that move cells a short
way, and not for ones that depend on a global property of the grid (the most
common colour, the largest object).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ContiguousGrad(torch.autograd.Function):
    """Identity forward; makes the incoming gradient contiguous on the way back.

    On MPS (torch 2.4.1), Conv2d's backward silently returns wrong weight and
    input gradients when the gradient it receives is a permuted view -- which is
    what `permute(...)` after the last conv hands it. The forward pass agrees
    with CPU to 2e-5 and the loss still goes down a little, so nothing raises:
    the model just fails to learn (loss stuck above uniform). Measured: the
    gradient of the final 1x1 conv's weight differed from CPU by 0.42 on a
    tensor whose largest entry was 0.43. Forcing a contiguous gradient fixes it.
    """

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad.contiguous()


class FiLMBlock(nn.Module):
    def __init__(self, channels, condition_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.film = nn.Linear(condition_dim, 2 * channels)

    def forward(self, x, condition):
        """Pre-norm residual: the stream itself is never squashed, as in the transformer blocks."""
        scale, shift = self.film(condition)[:, :, None, None].chunk(2, dim=1)
        h = self.norm1(x) * (1 + scale) + shift
        h = self.conv2(F.gelu(self.norm2(self.conv1(F.gelu(h)))))
        return x + h


class ActionCNN(nn.Module):
    def __init__(self, vocab_size, condition_dim, channels, depth):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, channels, padding_idx=0)
        self.blocks = nn.ModuleList([FiLMBlock(channels, condition_dim) for _ in range(depth)])
        self.norm = nn.GroupNorm(8, channels)
        self.to_grid = nn.Conv2d(channels, vocab_size, 1)
        self.copy_strength = nn.Parameter(torch.zeros(()))

    def forward(self, grid, action_embedding):
        """(B, H, W) grid in [-1, vocab-2], (B, condition_dim) -> (B, H*W, vocab) logits."""
        tokens = (grid.long() + 1).clamp(min=0)
        x = self.embed(tokens).permute(0, 3, 1, 2)
        # Padding is zeroed after every block, so a padded border cannot carry
        # information into the grid the way a real colour would.
        keep = (grid != -1).unsqueeze(1).to(x.dtype)
        for block in self.blocks:
            x = block(x, action_embedding) * keep
        logits = _ContiguousGrad.apply(self.to_grid(self.norm(x))).permute(0, 2, 3, 1).reshape(grid.shape[0], -1, self.vocab_size)
        copy = F.one_hot(tokens.reshape(grid.shape[0], -1), self.vocab_size)
        return logits + self.copy_strength * copy.to(logits.dtype)
