"""Trained networks, loaded one way for every evaluation and search script."""
import pathlib
from dataclasses import dataclass

import torch

from src.dreamer.config import load_config
from src.dreamer.data import ReplayBufferDataset, split_dataset
from src.dreamer.data.buffer import FLOAT_FIELDS
from src.dreamer.data.holdout import apply_holdout
from src.dreamer.stages import STAGE_ALIASES, STAGES
from src.dreamer.stages.world_model import predicted_next_state

EVALUATION_BATCH_SIZE = 512


class CopyModel:
    """Predicts that nothing changes. Scores copy_accuracy on cells and 0 on changed cells."""

    name = "copy"

    def predict_all(self, batch):
        return {"grid": batch["state"].view(len(batch["state"]), -1).clone()}

    def predict_grid(self, batch):
        return self.predict_all(batch)["grid"]


class TrainedModel:
    """A run directory's network: its config, its stage and its best checkpoint."""

    def __init__(self, run_dir, device):
        self.run_dir = pathlib.Path(run_dir)
        self.config = load_config(self.run_dir / "config.yaml")
        self.device = device
        self.name = STAGE_ALIASES.get(self.config["stage"], self.config["stage"])
        self.stage_class = STAGES[self.name]

    def build(self, train_subset, split_info, checkpoint=None):
        """`checkpoint`: a file name in the run directory (a snapshot, say) instead of the best checkpoint."""
        self.stage = self.stage_class(self.config, self.device, train_subset, split_info)
        # The run directory that was passed in wins, so a run folder can be moved or
        # renamed; the directory the config recorded at training time is the fallback.
        name = checkpoint or self.stage.checkpoint_name
        path = self.run_dir / name
        if not path.exists():
            path = pathlib.Path(self.config["checkpoint_dir"]) / name
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        for name, module in self.stage.modules.items():
            module.load_state_dict(checkpoint[name])
            module.eval()
        self.trained_epoch = checkpoint.get("epoch")
        self.stage.training = False

    @torch.no_grad()
    def predict_all(self, batch):
        """The predicted grid (flat, padded like the input) and, for the chain, its colour and mask."""
        out = self.stage.predict(batch, self.stage.oracle)
        result = {"grid": predicted_next_state(out["next_state_logits"], batch["state"].to(self.device)).cpu()}
        if "color_logits" in out:
            result["colour"] = out["color_logits"].argmax(dim=1).cpu()
            result["mask"] = (out["mask_logits"] > 0).cpu()
        if "reward" in out:
            head = self.stage.modules["reward_head"]
            result["reward"] = (out["reward"].float() * head.std + head.mean).cpu()
        return result

    @torch.no_grad()
    def predict_with_logits(self, batch):
        """The predicted grid (flat, as in `predict_all`) and the next-grid logits it was read from, on the device."""
        state = batch["state"].to(self.device)
        out = self.stage.predict(batch, self.stage.oracle)
        logits = out["next_state_logits"]
        return predicted_next_state(logits, state), logits

    def predict_grid(self, batch):
        return self.predict_all(batch)["grid"]


@dataclass
class LoadedRun:
    """A built network together with the data and splits it was trained on."""
    model: TrainedModel
    config: dict
    dataset: ReplayBufferDataset
    train: object
    val: object
    val_comp: object
    split_info: dict


def load_trained_run(run_dir, device, checkpoint=None):
    """Build a run's network and recreate its episode split and held-out triples."""
    model = TrainedModel(run_dir, device)
    config = model.config
    dataset = ReplayBufferDataset(config["buffer_path"], rewards=bool(config.get("load_rewards")),
                                  arc3=config.get("arc3_path", "arc3"))
    train, val, info = split_dataset(dataset, config["buffer_path"], config["seed"],
                                     config["val_fraction"], config["split_dir"])
    train, val, val_comp = apply_holdout(train, val, config, info)
    model.build(train, info, checkpoint)
    return LoadedRun(model, config, dataset, train, val, val_comp, info)


def batch_from_buffer_rows(data, indices):
    """A batch straight from the buffer's tensors, cast the way ReplayBufferDataset casts them."""
    return {key: value[indices].to(torch.float32 if key in FLOAT_FIELDS else torch.long)
            for key, value in data.items() if torch.is_tensor(value)}


# Old names, removed once every importer uses the new ones.
Loaded = LoadedRun
load_trained = load_trained_run
rows = batch_from_buffer_rows
BATCH = EVALUATION_BATCH_SIZE
