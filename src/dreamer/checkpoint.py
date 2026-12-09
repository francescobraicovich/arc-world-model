"""Saving and loading checkpoints with enough provenance to trust them."""
import os
import subprocess

import torch


def git_sha():
    """The commit this code came from: git if the tree is a checkout, else the
    DREAMER_GIT_SHA the sync script exports (the cluster copy has no .git)."""
    if os.environ.get("DREAMER_GIT_SHA"):
        return os.environ["DREAMER_GIT_SHA"]
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except Exception:
        return None


def save_checkpoint(path, modules, config, split_info, **extra):
    """Save module weights together with the config, split and commit that produced them."""
    torch.save({
        **{name: module.state_dict() for name, module in modules.items()},
        "config": config,
        "split": split_info,
        "git_sha": git_sha(),
        **extra,
    }, path)


def load_pretrained_encoder(encoder, config, save_path, split_info, device):
    """Initialise `encoder` from the checkpoint named in the config. Returns True if it was frozen.

    Refuses a source that this run overwrites: with both pointing at the same
    file, every run starts from the previous run's weights, which were trained
    on a different split, so the new validation set has already been seen.
    """
    if not config.get("use_pretrained_encoder", False):
        print("Training encoder from scratch.")
        return False

    path = config["pretrained_encoder_path"]
    if os.path.abspath(path) == os.path.abspath(save_path):
        raise ValueError(
            f"pretrained_encoder_path is this run's own output ({path}). Point it at a file "
            "no script writes, so weights and the split they were trained on stay traceable.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"pretrained_encoder_path {path} not found")

    checkpoint = torch.load(path, map_location=device)
    encoder.load_state_dict(checkpoint["state_encoder"])
    print(f"Loaded pretrained encoder from {path}")

    trained_on = (checkpoint.get("split") or {}).get("target_state_sha256")
    if trained_on is None:
        print(f"WARNING: {path} records no split. If it was trained on data that overlaps this "
              "run's validation set, the validation metrics are optimistic.")
    elif trained_on != split_info["target_state_sha256"]:
        raise ValueError(
            f"{path} was trained on a different split ({trained_on[:12]}...) than this run "
            f"({split_info['target_state_sha256'][:12]}...); its training data may be in this "
            "run's validation set.")

    if config.get("freeze_pretrained_encoder", False):
        for parameter in encoder.parameters():
            parameter.requires_grad = False
        print("Encoder parameters frozen.")
        return True
    print("Encoder parameters will be fine-tuned.")
    return False
