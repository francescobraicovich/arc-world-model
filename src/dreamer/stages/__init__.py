"""The training stages, each a thin description of what to build and compute.

Everything a stage has in common with the others -- the split, the loaders, the
optimizer, clipping, early stopping, checkpointing -- belongs to
`src/dreamer/trainer.py`, not here.

The three stages are the three networks the study compares on identical data:
`world_model` is the hierarchical one (colour, then selection mask, then next
grid), `flat_world_model` has the same encoder and one head, and
`cnn_world_model` is a convolutional network conditioned on the action.
"""
from src.dreamer.stages.world_model import CNNWorldModelStage, FlatWorldModelStage, WorldModelStage

STAGES = {stage.name: stage for stage in (WorldModelStage, FlatWorldModelStage, CNNWorldModelStage)}

# Old stage id -> current stage id, so a stage can be renamed without breaking the
# config.yaml of a finished run. Empty: no stage has been renamed yet.
STAGE_ALIASES = {}

__all__ = ["STAGES", "STAGE_ALIASES"]
