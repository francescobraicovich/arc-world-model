"""Deep rollouts (src/dreamer/deep_rollout.py): the programs, the per-row loss and the two readings of a step."""
import numpy as np
import torch

from src.dreamer.deep_rollout import (build_programs, grid_agreement, pad_like, rollout_programs, sample_program,
                                      summarise_rollouts, unpad)
from src.dreamer.losses.grid import PAD_VALUE, grid_cross_entropy, grid_cross_entropy_per_row


class ShiftInterpreter:
    """Action n adds n % 4 to every colour (mod 10): n % 4 == 0 changes nothing, and a grid never has one colour here."""

    num_actions = 8

    def decode_index(self, number):
        return (number, 0, 0)

    def apply(self, grid, action):
        return ((grid.astype(int) + action[0] % 4) % 10).astype(np.int8)


class ShiftModel:
    """Predicts the true shift, except that `wrong_step` (0-based) adds one too many; sees only the grid it is given."""

    def __init__(self, wrong_step=None):
        self.wrong_step = wrong_step
        self.calls = 0

    def predict_with_logits(self, batch):
        state = batch["state"]
        shift = (batch["action_colour"] % 4).view(-1, 1, 1)
        predicted = torch.where(state == PAD_VALUE, state, (state + shift) % 10)
        if self.wrong_step is not None and batch["step"] == self.wrong_step:
            predicted = torch.where(state == PAD_VALUE, state, (state + shift + 1) % 10)
        logits = torch.full((*state.shape, 11), -10.0)
        logits.scatter_(-1, (predicted + 1).clamp(min=0).unsqueeze(-1), 10.0)
        return predicted.view(len(state), -1), logits


def starts(count=6):
    rng = np.random.default_rng(0)
    grids = np.full((count, 5, 5), PAD_VALUE, dtype=np.int8)
    for i in range(count):
        h, w = rng.integers(2, 6, size=2)
        grids[i, :h, :w] = rng.integers(0, 10, size=(h, w))
    return grids


def test_per_row_loss_is_the_loss_of_each_row_alone():
    torch.manual_seed(0)
    logits = torch.randn(4, 3, 3, 11)
    grid = torch.randint(0, 10, (4, 3, 3))
    grid[1, 2, :] = PAD_VALUE
    grid[3] = PAD_VALUE
    grid[3, 0, 0] = 4
    per_row = grid_cross_entropy_per_row(logits, grid)
    for i in range(4):
        assert torch.allclose(per_row[i], grid_cross_entropy(logits[i:i + 1], grid[i:i + 1]), atol=1e-6)


def test_unpad_and_pad_round_trip():
    for grid in starts():
        assert np.array_equal(pad_like(unpad(grid), grid), grid)


def test_a_program_changes_the_grid_at_every_step_and_ends_when_no_action_does():
    interpreter = ShiftInterpreter()
    rng = np.random.default_rng(1)
    actions, states = sample_program(interpreter, starts()[0], np.arange(8), 20, rng)
    assert len(actions) == 20
    previous = starts()[0]
    for number, state in zip(actions, states):
        assert number % 4 != 0
        assert not np.array_equal(state, previous)
        assert np.array_equal(state, pad_like(interpreter.apply(unpad(previous), (number, 0, 0)), previous))
        previous = state
    actions, states = sample_program(interpreter, starts()[0], np.array([0, 4]), 20, rng)   # only no-ops
    assert actions == [] and states == []


def test_the_programs_hold_what_the_interpreter_gives():
    interpreter = ShiftInterpreter()
    programs = build_programs(interpreter, starts(), np.arange(8), 7, np.random.default_rng(2))
    assert programs["states"].shape == (6, 7, 5, 5) and programs["actions"].shape == (6, 7, 3)
    assert programs["length"].tolist() == [7] * 6
    grid = programs["start"][3].numpy()
    for step in range(7):
        grid = pad_like(interpreter.apply(unpad(grid), tuple(programs["actions"][3, step].tolist())), grid)
        assert np.array_equal(grid, programs["states"][3, step].numpy())


def run(model_wrong_step, depth=6):
    programs = build_programs(ShiftInterpreter(), starts(), np.arange(8), depth, np.random.default_rng(3))

    class Probe(ShiftModel):
        """Tells the model which step it is on (the real model does not need to know)."""
        def predict_with_logits(self, batch):
            batch["step"] = self.step
            return super().predict_with_logits(batch)

    model = Probe(model_wrong_step)
    original = model.predict_with_logits
    calls = {"n": 0}

    def counted(batch):
        # rollout_programs calls the open-loop reading, then the teacher-forced one, for each step in turn
        model.step = calls["n"] // 2
        calls["n"] += 1
        return original(batch)

    model.predict_with_logits = counted
    return programs, rollout_programs(model, programs, depth, batch_size=64)


def test_a_perfect_model_is_exact_and_has_no_loss_in_both_readings():
    programs, scores = run(None)
    for mode in ("open", "forced"):
        assert scores[f"{mode}_exact"].all()
        assert np.allclose(scores[f"{mode}_cells"], 1.0)
        assert (scores[f"{mode}_loss"] < 1e-3).all()
    assert scores["open_alive"].all()
    assert not scores["copy_exact"][:, 0].any()               # the first step changes the grid (later ones may undo it)


def test_one_wrong_step_ruins_the_open_loop_afterwards_but_not_the_teacher_forced_reading():
    programs, scores = run(2)
    assert scores["open_exact"][:, :2].all() and not scores["open_exact"][:, 2].any()
    assert not scores["open_exact"][:, 3:].any()               # fed its own wrong grid, the model never recovers
    assert not scores["open_alive"][:, 2:].any()
    assert scores["forced_exact"][:, 3:].all()                 # a true grid in, a right grid out
    assert (scores["open_loss"][:, 3:] > 1.0).all()


def test_programs_that_end_early_count_only_while_they_run():
    programs = build_programs(ShiftInterpreter(), starts(), np.arange(8), 6, np.random.default_rng(4))
    programs["length"] = torch.tensor([6, 6, 3, 3, 1, 1])
    summary = summarise_rollouts({"open_exact": np.ones((6, 6))}, programs["length"].numpy(), 6, 0)
    assert summary["n_by_horizon"] == [6, 4, 4, 2, 2, 2]


def test_agreement_ignores_padding():
    truth = torch.tensor([[1, 2, PAD_VALUE, PAD_VALUE], [1, 2, PAD_VALUE, PAD_VALUE]])
    predicted = torch.tensor([[1, 2, PAD_VALUE, PAD_VALUE], [1, 3, PAD_VALUE, PAD_VALUE]])
    exact, cells = grid_agreement(predicted, truth)
    assert exact.tolist() == [True, False] and cells.tolist() == [1.0, 0.5]
