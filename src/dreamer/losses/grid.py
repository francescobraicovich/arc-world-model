"""The loss over padded grids: cross-entropy that ignores padding."""
import torch.nn.functional as F

PAD_VALUE = -1
PAD_CLASS = 0


def grid_cross_entropy(logits, grid):
    """Mean cross-entropy over the non-padding cells of a grid.

    Args:
        logits: (B, H, W, C) decoder logits.
        grid: (B, H, W) or (B, 1, H, W) with values in [-1, C-2]; -1 is padding.

    Targets are shifted by +1, so class 0 means padding and class c+1 means value
    c. That matches the encoders, which embed (x + 1) with padding_idx=0. Padding
    is ignored rather than predicted.

    Passing a raw grid to F.cross_entropy instead makes -1 an out-of-range class
    index: CPU and CUDA raise IndexError, MPS silently returns a wrong number.
    """
    if grid.dim() == 4 and grid.shape[1] == 1:
        grid = grid.squeeze(1)
    batch, height, width, num_classes = logits.shape
    return F.cross_entropy(
        logits.reshape(batch * height * width, num_classes),
        (grid.long() + 1).reshape(batch * height * width),
        ignore_index=PAD_CLASS,
    )



def grid_cross_entropy_per_row(logits, grid):
    """The cross-entropy of `grid_cross_entropy`, one value per row: the mean over that row's non-padding cells.

    `grid_cross_entropy` returns one number for the whole batch, which is what training needs; an evaluation that
    resamples groups needs the value of each row.
    """
    if grid.dim() == 4 and grid.shape[1] == 1:
        grid = grid.squeeze(1)
    batch, height, width, num_classes = logits.shape
    target = (grid.long() + 1).reshape(batch, height * width)
    per_cell = F.cross_entropy(logits.reshape(batch * height * width, num_classes), target.reshape(-1),
                               ignore_index=PAD_CLASS, reduction="none").view(batch, height * width)
    cells = (target != PAD_CLASS).sum(1).clamp(min=1)
    return per_cell.sum(1) / cells
