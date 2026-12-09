"""Seeding, device selection and the weight initialisation the predictors apply."""
import os
import random

import numpy as np
import torch
import torch.nn as nn


def seed_everything(seed: int) -> torch.Generator:
    """Seed python, numpy and torch (every device) and return a generator for DataLoader shuffling.

    Shuffling from its own generator keeps the batch order independent of how many
    random numbers model construction consumed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def get_device():
    """The best available device: Apple GPU, then CUDA, then CPU.

    `DREAMER_DEVICE` overrides the choice, which is how the tests pin themselves
    to CPU. They used to do it by replacing `torch.backends.mps.is_available`,
    which torch 2.14's dynamo breaks on -- it reads `__wrapped__` off that
    function at import time.
    """
    forced = os.environ.get("DREAMER_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def update_ema(target_model, source_model, decay):
    """Move `target_model` a fraction (1 - decay) of the way towards `source_model`."""
    with torch.no_grad():
        for target, source in zip(target_model.parameters(), source_model.parameters()):
            target.data.mul_(decay).add_(source.data, alpha=1 - decay)


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def initialize_weights(module):
    """
    Initializes weights for layers in a PyTorch module.

    Args:
        module (nn.Module): The module whose layers will be initialized.
    """
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            # Kaiming Normal initialization for Conv2d layers
            # Recommended for layers followed by ReLU or LeakyReLU activations
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            # Kaiming Normal initialization for Linear layers
            # Recommended for layers followed by ReLU or GELU activations
            # For other activations like Tanh or Sigmoid, Xavier/Glorot might be preferred
            # but most modern networks use ReLU/GELU.
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            # Example for Xavier/Glorot if needed for specific linear layers:
            # if hasattr(m, 'activation') and m.activation == 'tanh':
            #     nn.init.xavier_normal_(m.weight)
            # else:
            #     nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            # if m.bias is not None:
            #     nn.init.constant_(m.bias, 0)

        elif isinstance(m, nn.Embedding):
            # Initialize embedding layers with a normal distribution (small std dev)
            nn.init.normal_(m.weight, mean=0, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            # Initialize LayerNorm weights to 1 and biases to 0
            # This is a common practice for LayerNorm initialization
            if m.elementwise_affine: # LayerNorm has learnable affine parameters
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
        # Note: For nn.Parameter tensors that are not part of a standard layer (e.g., ViT's cls_token, pos_embedding),
        # they need to be initialized manually in their respective module's __init__ method,
        # as module.apply() or module.modules() won't directly process them in the same way as nn.Module instances.


def one_hot(indices, num_classes):
    """Float one-hot rows, as the action embedders and mask predictor expect."""
    return torch.nn.functional.one_hot(indices, num_classes=num_classes).float()
