"""Fast checks of the data the networks are trained on. `pytest tests/` (~20 s, CPU).

Each test pins down one property that, if it broke, would change a result
without raising anything: the split leaking episodes, a held-out triple
reaching training, padding reaching a loss, rollouts reading the buffer's
metadata instead of the predicted grid's.

They need the training buffer (data/rb_mixed20000010_default.pt, see
configs/base.yaml for how to regenerate it) and skip without it.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

from src.dreamer.actions import NUM_S, NUM_T
from src.dreamer.data.holdout import _pairs, apply_holdout, triple_ids
from src.dreamer.data.metadata import grid_metadata
from src.dreamer.losses.grid import grid_cross_entropy
from src.dreamer.stages.world_model import predicted_next_state

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

BUFFER = REPO / "data" / "rb_mixed20000010_default.pt"
ROWS = 3000
pytestmark = pytest.mark.skipif(not BUFFER.exists(), reason=f"{BUFFER} not found")


def test_metadata_matches_the_generator(small):
    data = small["dataset"].data
    for suffix, field in (("", "state"), ("_next", "next_state"), ("_target", "target_state")):
        computed = grid_metadata(data[field])
        for key, value in computed.items():
            assert torch.equal(value, data[key + suffix]), f"{key}{suffix}"


def test_split_never_shares_an_episode(small):
    targets = small["dataset"].data["target_state"].reshape(ROWS, -1)
    train = {tuple(t.tolist()) for t in targets[small["train"].indices]}
    val = {tuple(t.tolist()) for t in targets[small["val"].indices]}
    assert not train & val


def test_holdout_keeps_every_pair_and_drops_every_triple(small):
    config, data = small["config"], small["dataset"].data
    info = dict(small["info"])
    train, val, val_comp = apply_holdout(small["train"], small["val"], config, info)
    ids = triple_ids(data, NUM_S, NUM_T)
    heldout = set(ids[val_comp.indices].tolist())
    assert heldout and not heldout & set(ids[train.indices].tolist())
    assert not heldout & set(ids[val.indices].tolist())
    assert set(val.indices) | set(val_comp.indices) == set(small["val"].indices)

    def split(t):
        return t // (NUM_S * NUM_T), (t // NUM_T) % NUM_S, t % NUM_T
    # Every held-out triple's pairs occur in some other triple of the buffer...
    kept = set(ids.tolist()) - set(json.loads(Path(info["holdout_file"]).read_text())["heldout_triples"])
    kept_pairs = set().union(*(_pairs(*split(t)) for t in kept))
    assert all(_pairs(*split(t)) <= kept_pairs for t in heldout)
    # ... and the count of those whose pairs miss *training* is what was recorded.
    train_pairs = set().union(*(_pairs(*split(t)) for t in set(ids[train.indices].tolist())))
    assert info["uncovered_heldout_triples"] == sum(not _pairs(*split(t)) <= train_pairs
                                                    for t in json.loads(Path(info["holdout_file"]).read_text())["heldout_triples"])

    seen = dict(config, holdout={**config["holdout"], "exclude_from_training": False})
    train_seen, val_seen, comp_seen = apply_holdout(small["train"], small["val"], seen, dict(small["info"]))
    assert train_seen.indices == small["train"].indices
    assert val_seen.indices == val.indices and comp_seen.indices == val_comp.indices


def test_padding_never_reaches_the_loss():
    grid = torch.randint(0, 11, (4, 10, 10))
    grid[:, 6:, :] = -1
    logits = torch.randn(4, 10, 10, 12)
    changed = logits.clone()
    changed[:, 6:, :] = torch.randn(4, 4, 10, 12) * 100
    assert torch.allclose(grid_cross_entropy(logits, grid), grid_cross_entropy(changed, grid))


def test_predicted_grid_is_padded_like_the_input():
    state = torch.randint(0, 11, (4, 10, 10))
    state[:, :, 7:] = -1
    predicted = predicted_next_state(torch.randn(4, 10, 10, 12), state)
    assert torch.equal(predicted.view(4, 10, 10) == -1, state == -1)

def test_chains_follow_episodes():
    from evaluate import chains
    state = torch.arange(6).view(6, 1, 1).repeat(1, 2, 2)
    next_state = state + 1
    next_state[2] = 99  # episode boundary after row 2
    data = {"state": state, "next_state": next_state}
    assert chains(data, list(range(6))) == [[0, 1, 2], [3, 4, 5]]
    assert chains(data, list(range(6)), key=[0, 0, 0, 0, 1, 1]) == [[0, 1, 2], [3], [4, 5]]

def test_action_numbering_is_the_buffers():
    from src.dreamer.search.interpreter import ACTIONS, NUM_ACTIONS, action_index
    assert len(ACTIONS) == NUM_ACTIONS == 2070
    for a in (0, 17, 18, 89, 90, 2069):
        assert action_index(*ACTIONS[a].tolist()) == a


def test_a_two_action_puzzle_is_always_explained_within_two(small):
    """The audit must find the hidden program's own length at most; it once missed some by deduplicating on one example."""
    from src.dreamer.search.interpreter import load_dsl
    from src.dreamer.search.puzzles import make_puzzles, shortest_within_two
    arc3 = REPO / "arc3"
    if not arc3.exists():
        pytest.skip("needs the arc3 checkout next to this repository")
    run, _ = load_dsl(str(arc3))
    states = small["dataset"].data["state"][:2000].long()
    for puzzle in make_puzzles(states, 2, 3, seed=11, run=run):
        assert shortest_within_two(puzzle, run) in (1, 2)
