"""One-step puzzles ranked by a network's likelihood of the examples, and checked in the interpreter."""
import numpy as np
import torch

from src.dreamer.data.metadata import grid_metadata
from src.dreamer.search.interpreter import ACTIONS, pad10

MOVES = ("rotate_180", "rotate_90", "flip_vertical", "flip_horizontal", "move_down_superfluid")


def one_step_tasks(count, seed):
    challenges = torch.load("data/test-challenges.pt", weights_only=False)
    traces = torch.load("data/test-traces.pt", weights_only=False)
    steps = {}
    for key, example in zip(traces["challenge_key"], traces["example_idx"].tolist()):
        if example == 0:
            steps[key] = steps.get(key, 0) + 1
    picked = [i for i, key in enumerate(challenges["keys"]) if steps.get(key) == 1]
    order = torch.randperm(len(picked), generator=torch.Generator().manual_seed(seed)).tolist()
    # The hidden action, for breaking results down by what kind of action it was.
    hidden = {}
    for row, (key, example) in enumerate(zip(traces["challenge_key"], traces["example_idx"].tolist())):
        if example == 0 and key not in hidden:
            hidden[key] = int(traces["action_transform"][row])
    challenges["hidden_transform"] = [hidden.get(key) for key in challenges["keys"]]
    return challenges, [picked[i] for i in order[:count]]


@torch.no_grad()
def model_scores(model, inputs, outputs):
    """log p(outputs | inputs, action) for every action, summed over the pairs. (2484,)"""
    total = torch.zeros(len(ACTIONS))
    for grid_in, grid_out in zip(inputs, outputs):
        state = pad10(grid_in).expand(len(ACTIONS), 10, 10).contiguous()
        target = pad10(grid_out).view(-1)
        batch = {"state": state, "action_colour": ACTIONS[:, 0], "action_selection": ACTIONS[:, 1],
                 "action_transform": ACTIONS[:, 2], **grid_metadata(state)}
        logits = model.stage.predict(batch)["next_state_logits"].cpu().view(len(ACTIONS), 100, -1)
        # Colour classes only: class 0 is padding, never a target (grid_cross_entropy).
        logp = logits[..., 1:].log_softmax(-1)
        cells = target != -1
        picked = logp[:, cells, :].gather(2, target[cells].view(1, -1, 1).expand(len(ACTIONS), -1, 1))
        total += picked.squeeze(-1).sum(1)
    return total


def evaluate_ranking(order, inputs, outputs, test_input, solution, run, unpad, max_calls):
    """Try actions in `order` in the DSL; the first that fits every pair is the answer."""
    targets = [unpad(o.numpy()) for o in outputs]
    for calls, a in enumerate(order[:max_calls].tolist(), start=1):
        fits = True
        for grid_in, target in zip(inputs, targets):
            out = run(ACTIONS[a], grid_in.numpy())
            if out is None or out.shape != target.shape or not np.array_equal(out, target):
                fits = False
                break
        if fits:
            out = run(ACTIONS[a], test_input.numpy())
            solved = out is not None and np.array_equal(out, unpad(solution.numpy()))
            return {"calls": calls, "found": True, "solved": bool(solved)}
    return {"calls": max_calls, "found": False, "solved": False}


def summarise(results):
    calls = sorted(r["calls"] for r in results)
    return {"tasks": len(results),
            "found": sum(r["found"] for r in results) / len(results),
            "solved": sum(r["solved"] for r in results) / len(results),
            "first_try": sum(r["calls"] == 1 and r["solved"] for r in results) / len(results),
            "median_calls": calls[len(calls) // 2],
            "mean_calls": sum(calls) / len(calls),
            "calls_quantiles": {q: calls[min(int(q * len(calls)), len(calls) - 1)]
                                for q in (0.25, 0.5, 0.75, 0.9)}}


