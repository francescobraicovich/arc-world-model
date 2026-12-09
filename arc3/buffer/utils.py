import numpy as np
from typing import Dict, Any, Tuple
import torch

from action_space import ARCActionSpace

# Grid-filtering by size (task_key, example_index) now lives in
# buffer/generation_core.py::filter_grids_by_size -- the version that used
# to live here read the wrong target grid (a task's held-out test solution
# instead of the specific train example's own output).

def count_unique_colors(grid: np.ndarray) -> int:
    """Return the number of unique colors in the grid."""
    return len(np.unique(grid))


def get_selection_mask(action_space: ARCActionSpace, action: Dict[str, int], grid: np.ndarray) -> np.ndarray:
    """
    Given an action and a grid, return the boolean selection mask for the action.
    """
    _, selection_fn, _ = action_space.decode(action)
    # Some selectors require a color argument, others do not
    try:
        mask = selection_fn(grid, action["colour"])
    except TypeError:
        mask = selection_fn(grid)
    # Ensure mask is 2D boolean
    if mask.ndim == 3:
        mask = np.any(mask, axis=0)
    return mask.astype(bool)


def validate_colors(grid: np.ndarray, name: str = "grid") -> None:
    """
    Validate that all colors in a grid are within the valid ARC range [0, 10].
    """
    if grid.min() < 0 or grid.max() > 10:
        raise ValueError(f"Colors in {name} are outside valid ARC range [0, 10]. "
                        f"Found range [{grid.min()}, {grid.max()}]")


def get_grid_shape(grid: np.ndarray) -> Tuple[int, int]:
    """
    Return the shape (height, width) of the grid.
    """
    return tuple(grid.shape)


def count_unique_colors_exclude_padding(grid: np.ndarray, padding_val: int = -1) -> int:
    """
    Return the number of unique colors in the grid, excluding the padding value.
    """
    unique = np.unique(grid)
    unique_no_pad = unique[unique != padding_val]
    return len(unique_no_pad)


def most_present_color_exclude_padding(grid: np.ndarray, padding_val: int = -1) -> int:
    """
    Return the color value that appears most frequently in the grid, excluding the padding value.
    If the grid is empty or only contains padding, return -1.
    """
    flat = grid.flatten()
    flat_no_pad = flat[flat != padding_val]
    if flat_no_pad.size == 0:
        return -1
    vals, counts = np.unique(flat_no_pad, return_counts=True)
    return int(vals[np.argmax(counts)])

def least_present_color_exclude_padding(grid: np.ndarray, padding_val: int = -1) -> int:
    """
    Return the color value that appears least frequently in the grid, excluding the padding value.
    If the grid is empty or only contains padding, return -1.
    """
    flat = grid.flatten()
    flat_no_pad = flat[flat != padding_val]
    if flat_no_pad.size == 0:
        return -1
    vals, counts = np.unique(flat_no_pad, return_counts=True)
    return int(vals[np.argmin(counts)])

def validate_grid_padding(padded_grid: np.ndarray, original_shape: tuple, canvas_size: int, grid_name: str):
    """
    Validate that a padded grid has correct padding structure:
    - Padded regions (outside original_shape) should contain only -1s
    - Non-padded regions (within original_shape) should not contain any -1s
    
    Args:
        padded_grid: The padded grid to validate
        original_shape: (height, width) of the original unpadded grid
        canvas_size: Size of the padded canvas
        grid_name: Name of the grid for error messages
    """
    orig_h, orig_w = original_shape
    
    # Check that non-padded region doesn't contain -1s
    non_padded_region = padded_grid[:orig_h, :orig_w]
    if np.any(non_padded_region == -1):
        raise AssertionError(f"Non-padded region of {grid_name} contains -1s, which should only appear in padding")
    
    # Check that padded regions contain only -1s
    # Right padding (if exists)
    if orig_w < canvas_size:
        right_padding = padded_grid[:orig_h, orig_w:]
        if not np.all(right_padding == -1):
            raise AssertionError(f"Right padding of {grid_name} contains non-(-1) values")
    
    # Bottom padding (if exists)
    if orig_h < canvas_size:
        bottom_padding = padded_grid[orig_h:, :]
        if not np.all(bottom_padding == -1):
            raise AssertionError(f"Bottom padding of {grid_name} contains non-(-1) values")

def load_buffer_from_pt(filepath: str) -> Dict[str, Any]:
    """
    Load replay buffer data from a PyTorch .pt file.
    
    Args:
        filepath: Path to the .pt file
        
    Returns:
        Dictionary containing the buffer data with torch tensors
    """
    return torch.load(filepath)