"""`pytest tests/` -- the properties the I-have-a-dreamer study relies on (~30 s)."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


def test_every_solver_solves_its_task():
    result = subprocess.run([sys.executable, "check_solvers.py"], cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-2000:]
    assert "All solvers passed" in result.stdout


@pytest.mark.parametrize("rows", [500])
def test_buffer_generation_is_deterministic(tmp_path, rows):
    """Same config and seed, same buffer, bit for bit -- which is what lets a
    world model's training data be regenerated instead of shipped."""
    outputs = []
    for name in ("a.pt", "b.pt"):
        path = tmp_path / name
        subprocess.run([sys.executable, "buffer/rb_generator_factorized.py",
                        "--buffer-size", str(rows), "--out", str(path)],
                       cwd=REPO, check=True, capture_output=True)
        outputs.append(torch.load(path, weights_only=False))
    a, b = outputs
    for key, value in a.items():
        if torch.is_tensor(value):
            assert torch.equal(value, b[key]), key


def test_padding_and_masks_are_consistent(tmp_path):
    path = tmp_path / "c.pt"
    subprocess.run([sys.executable, "buffer/rb_generator_factorized.py",
                    "--buffer-size", "300", "--out", str(path)],
                   cwd=REPO, check=True, capture_output=True)
    data = torch.load(path, weights_only=False)
    padded = data["state"] == -1
    assert torch.equal(padded, data["next_state"] == -1)
    assert torch.equal(padded, data["selection_mask"] == -1)
    assert not (data["state"] == data["next_state"]).flatten(1).all(1).any(), \
        "the generator rejects actions that change nothing"


def test_colour_ranking_ties_do_not_depend_on_the_cpu():
    """np.argsort is unstable on CPUs with AVX512 (it uses SIMD sorting networks),
    so tied colours were ranked differently on different machines and ~3% of
    transitions came out different on a cluster. The DSL now sorts stably."""
    import numpy as np
    from dsl.colour import ColorSelector
    # colours 1, 2, 3 each appear twice: a three-way tie for most common
    grid = np.array([[1, 1, 2], [2, 3, 3]])
    ranked = [ColorSelector.nth_most_common(grid, rank=rank) for rank in range(3)]
    assert ranked == [3, 2, 1]
