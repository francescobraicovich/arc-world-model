"""The action numbering has one source (src/dreamer/actions.py); everything else must agree with it (docs/PLAN.md, E7 and E8 in arc3)."""
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dreamer.actions import COLOUR_FNS, NUM_C, NUM_S, NUM_T, SELECTION_FNS, TRANSFORM_FNS  # noqa: E402
from src.dreamer.data.buffer import OLD_SELECTION_TO_NEW, ReplayBufferDataset, renumber_old_selections  # noqa: E402
from src.dreamer.search.interpreter import ACTIONS, NUM_ACTIONS, check_against_arc3, load_dsl  # noqa: E402
from src.dreamer.search.relax import SIZES  # noqa: E402


def test_the_sizes_are_the_lengths_of_the_name_lists():
    assert (NUM_C, NUM_S, NUM_T) == (23, 5, 18) == SIZES
    assert (len(COLOUR_FNS), len(SELECTION_FNS), len(TRANSFORM_FNS)) == (NUM_C, NUM_S, NUM_T)
    assert len(set(SELECTION_FNS)) == NUM_S, "a selection is listed twice"
    assert NUM_ACTIONS == 2070 == len(ACTIONS)


def test_the_base_config_agrees():
    embedders = yaml.safe_load((ROOT / "configs/base.yaml").read_text())["action_embedders"]
    assert [embedders[f"action_{name}_embedder"]["num_actions"] for name in ("color", "selection", "transform")] == [NUM_C, NUM_S, NUM_T]


def test_arc3s_default_preset_is_the_one_described():
    pytest.importorskip("scipy", reason="arc3's DSL needs scipy")
    load_dsl(str(ROOT / "arc3"))      # raises if the preset and actions.py disagree
    check_against_arc3()


def test_an_old_buffers_selection_column_is_renumbered_without_touching_anything_else():
    # old: 0 all_cells, 1 colour, 2 contact4_2, 3 colour (duplicate), 4 independent_cells_4, 5 grid_border
    old_names = ["all_cells", "colour", "contact4_2", "colour", "independent_cells_4", "grid_border"]
    assert [SELECTION_FNS[new] for new in OLD_SELECTION_TO_NEW] == old_names
    buffer = {"action_selection": torch.tensor([0, 1, 2, 3, 4, 5, 3]), "state": torch.zeros(7, 2, 2)}
    renumber_old_selections(buffer)
    assert buffer["action_selection"].tolist() == [0, 1, 2, 1, 3, 4, 1]
    assert buffer["state"].sum() == 0


def test_the_loader_detects_an_old_buffer_and_leaves_a_new_one_alone(tmp_path):
    def save(selection):
        path = tmp_path / f"b{selection.sum().item()}.pt"
        torch.save({"state": torch.zeros(len(selection), 10, 10, dtype=torch.int8),
                    "action_selection": selection.to(torch.int8)}, path)
        return path
    old = ReplayBufferDataset(save(torch.tensor([0, 1, 3, 5])))
    assert old.data["action_selection"].tolist() == [0, 1, 1, 4]
    new = ReplayBufferDataset(save(torch.tensor([0, 1, 3, 4])))
    assert new.data["action_selection"].tolist() == [0, 1, 3, 4]
    forced = ReplayBufferDataset(save(torch.tensor([0, 3, 3, 4])), old_selection_numbering=True)
    assert forced.data["action_selection"].tolist() == [0, 1, 1, 3]
