"""What every stage shares: a state encoder, and how it may be initialised."""
import os

from src.dreamer.checkpoint import load_pretrained_encoder
from src.dreamer.nn import build
from src.dreamer.trainer import Stage, StepOutput

__all__ = ["EncoderStage", "StepOutput"]


class EncoderStage(Stage):
    """A stage built around one state encoder, optionally initialised from a checkpoint.

    Subclasses build their modules in `setup` and fill `self.modules` and
    `self.trainable`.

    **Construction order is load-bearing.** Modules draw their initial weights
    from the global RNG that `seed_everything` seeded, so building them in a
    different order gives a different initialisation and a different training
    run. Each `setup` therefore builds its modules in the same order the script
    it replaces did, which is what lets the two be compared. Reordering is a
    change to the experiment, not a tidy-up.
    """

    def __init__(self, config, device, train_subset, split_info):
        self.config = config
        self.device = device
        self.split_info = split_info
        self.encoder_frozen = False
        self.setup(config, device, train_subset)
        if self.encoder_frozen:
            self.trainable.pop("state_encoder", None)
        unknown = set(self.trainable) - set(self.modules)
        if unknown:
            raise ValueError(f"{self.name}: trainable modules missing from `modules`: {unknown}")

    def build_encoder(self):
        """The state encoder, initialised from `pretrained_encoder_path` if the config says so."""
        encoder = build.state_encoder(self.config).to(self.device)
        save_path = os.path.join(self.config["checkpoint_dir"], self.checkpoint_name)
        self.encoder_frozen = load_pretrained_encoder(
            encoder, self.config, save_path, self.split_info, self.device)
        return encoder

    def setup(self, config, device, train_subset):
        raise NotImplementedError
