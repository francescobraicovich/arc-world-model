"""Fast CPU checks of the beam search over gradient proposals (src/dreamer/search/proposal_beam.py)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("DREAMER_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from src.dreamer.search.interpreter import ACTIONS, NUM_ACTIONS, action_index  # noqa: E402
from src.dreamer.search.methods import Counter  # noqa: E402
from src.dreamer.search.proposal_beam import (Proposer, beam_settings, beam_with_candidates,  # noqa: E402
                                              network_ranked_candidates, proposed_candidates,
                                              search_entries)
from src.dreamer.search.proposals import Settings, score_actions  # noqa: E402
from test_proposals import tiny_model  # noqa: E402

EXAMPLES = 3


def entries(count):
    return torch.randint(0, 10, (count, EXAMPLES, 10, 10))


def targets():
    return torch.randint(0, 10, (EXAMPLES, 10, 10))


@pytest.mark.parametrize("variational", [False, True])
@pytest.mark.parametrize("rescore", [0, 100])
def test_proposed_candidates_are_valid_distinct_and_counted(variational, rescore):
    model = tiny_model(variational)
    settings = Settings(steps=3, restarts=2, rescore=rescore, snapping="gaussian" if variational else "euclidean")
    states = entries(3)
    for count in (32, 64, 100):
        lists, passes = proposed_candidates(model, states, targets(), settings, count, torch.Generator().manual_seed(0))
        assert len(lists) == 3
        for actions in lists:
            assert len(actions) == count == len(set(actions))
            assert all(0 <= a < NUM_ACTIONS for a in actions)
        assert passes == 3 * (3 * settings.steps * settings.restarts * EXAMPLES + rescore * EXAMPLES)


def test_the_tuned_settings_follow_the_kind_of_network():
    assert beam_settings(tiny_model(False)).snapping == "euclidean"
    assert beam_settings(tiny_model(True)).snapping == "gaussian"
    tuned = beam_settings(tiny_model(True), rescore=400)
    assert (tuned.start, tuned.objective, tuned.steps, tuned.restarts, tuned.rescore) == ("diverse", "cross_entropy", 150, 16, 400)


def test_rescoring_orders_the_candidates_by_the_hard_action_loss():
    model = tiny_model(False)
    states, goal = entries(1), targets()
    lists, _ = proposed_candidates(model, states, goal, Settings(steps=3, restarts=2, rescore=100), 100, torch.Generator().manual_seed(0))
    losses = score_actions(model, states[0], goal, torch.tensor(lists[0]), "cross_entropy")
    assert torch.equal(losses, losses.sort().values)


def test_network_ranked_candidates_are_the_smallest_losses_of_all_actions():
    model = tiny_model(False)
    states, goal = entries(2), targets()
    lists, passes = network_ranked_candidates(model, states, goal, 64)
    assert passes == 2 * EXAMPLES * NUM_ACTIONS
    for i, actions in enumerate(lists):
        losses = score_actions(model, states[i], goal, torch.arange(NUM_ACTIONS), "cross_entropy")
        assert len(actions) == len(set(actions)) == 64
        assert sorted(losses[actions].tolist()) == sorted(losses.sort().values[:64].tolist())


def test_the_batched_gradient_lowers_every_runs_loss_and_keeps_entries_apart():
    model = tiny_model(False)
    states, goal = entries(3), targets()
    settings = Settings(steps=1, restarts=4)
    _, before = search_entries(model, states, goal, settings, torch.Generator().manual_seed(1))
    _, after = search_entries(model, states, goal, Settings(steps=40, restarts=4), torch.Generator().manual_seed(1))
    assert before.shape == after.shape == (3, 4)
    assert (after < before).all()


# A hand-made puzzle in a stand-in interpreter: colour index 0 adds the transform index to every cell,
# colour index 1 reverses the rows, any other colour index fails.
def fake_run(action, grid):
    colour, _, transform = (int(x) for x in action)
    if colour == 0:
        return np.where(grid >= 0, (grid + transform) % 10, -1)
    if colour == 1:
        return grid[::-1].copy()
    return None


def hand_made_puzzle():
    torch.manual_seed(0)
    grids = torch.randint(0, 10, (EXAMPLES + 1, 10, 10))
    hidden = [action_index(0, 0, 3), action_index(1, 0, 0)]
    outs = [torch.from_numpy(fake_run(ACTIONS[hidden[1]], fake_run(ACTIONS[hidden[0]], g.numpy()))).long() for g in grids]
    return {"program": hidden, "inputs": grids[:EXAMPLES], "outputs": torch.stack(outs[:EXAMPLES]),
            "test_input": grids[EXAMPLES], "test_output": outs[EXAMPLES]}


def test_the_beam_finds_the_program_when_the_proposals_are_an_oracle_list():
    puzzle = hand_made_puzzle()
    hidden = puzzle["program"]
    junk = [action_index(2, 0, t) for t in range(18)] + [action_index(3, 1, t) for t in range(18)]
    shown = []

    def oracle(states):
        shown.append(len(states))
        return [(junk + hidden)[::-1][:64] for _ in range(len(states))], 0

    result = beam_with_candidates(puzzle, fake_run, oracle, torch.device("cpu"), max_depth=2)
    assert result["found"] and result["solved"] and result["program"] == hidden and result["found_length"] == 2
    assert shown == [1, 1]                                    # one valid child survives each depth: the junk fails to run
    assert result["runs"] >= 2 * (len(junk) + 2) * EXAMPLES   # every candidate on every example, at both depths
    assert result["network_passes"] == 0 and result["interpreter_seconds"] >= 0


def test_the_beam_does_not_find_a_program_the_candidates_cannot_make():
    puzzle = hand_made_puzzle()
    only_additions = [action_index(0, 0, t) for t in range(18)]
    result = beam_with_candidates(puzzle, fake_run, lambda states: ([only_additions] * len(states), 0), torch.device("cpu"), max_depth=2)
    assert not result["found"] and result["program"] is None and result["found_length"] is None


def test_the_beam_is_at_most_as_wide_as_asked_and_children_are_distinct():
    puzzle = hand_made_puzzle()
    widths = []

    def additions(states):
        widths.append(len(states))
        return [[action_index(0, 0, t) for t in range(1, 10)] for _ in range(len(states))], 0

    beam_with_candidates(puzzle, fake_run, additions, torch.device("cpu"), max_depth=3, beam=4)
    assert widths[0] == 1 and max(widths) <= 4


def test_the_proposer_adds_up_passes_and_the_interpreter_runs():
    puzzle = hand_made_puzzle()
    counted = Counter(fake_run)
    proposer = Proposer(counted, lambda states: ([[action_index(0, 0, 1), action_index(1, 0, 0)]] * len(states), 7), torch.device("cpu"))
    kids, cost = proposer(puzzle["inputs"].unsqueeze(0))
    assert cost == 7 and proposer.passes == 7 and counted.runs == 2 * EXAMPLES
    assert kids.shape == (1, EXAMPLES, NUM_ACTIONS, 10, 10)
    assert (kids[0, :, action_index(0, 0, 1)] != -5).all() and (kids[0, :, 0] == -5).all()
