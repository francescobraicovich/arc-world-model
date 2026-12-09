#!/usr/bin/env python3
"""Real model outputs for the writeup's interactive figures -> <out>.

    python scripts/report/export_demo.py runs/post1/chain_seed0 runs/post1/flat_seed0 runs/post1/cnn_seed0 --out runs/post1/demo.json

* `transitions`: validation transitions, a few per kind of transform, with the
  true colour, mask and next grid and what each model predicted. For the chain
  that includes its colour distribution and per-cell mask probabilities, the
  intermediate values the figure draws.
* `tasks`: one-step synthetic tasks with the chain's and the flat model's
  ranking of the 2,484 actions, and where the true action landed.
* `holdout`: how many action triples sit in each (selection, transform) cell,
  and how many of them were held out.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from src.dreamer.actions import COLOUR_FNS, SELECTION_FNS, TRANSFORM_FNS  # noqa: E402
from src.dreamer.data import ReplayBufferDataset, split_dataset  # noqa: E402
from src.dreamer.data.holdout import apply_holdout, triple_ids  # noqa: E402
from src.dreamer.inference import TrainedModel, rows  # noqa: E402
from src.dreamer.search.interpreter import ACTIONS, action_index  # noqa: E402
from src.dreamer.search.ranking import model_scores, one_step_tasks  # noqa: E402
from src.dreamer.stages.world_model import predicted_next_state  # noqa: E402
from src.dreamer.utils import get_device  # noqa: E402

KINDS = {"new_colour_3": 3, "flip_vertical": 3, "flip_horizontal": 2, "rotate_90": 3, "rotate_180": 2,
         "move_down_superfluid": 3, "background_colour": 2, "invert_colors": 2}
MAX_SIDE = 7  # small grids draw better


def unpad(grid):
    """A grid padded with -1 down to its content."""
    keep_rows = (grid != -1).any(axis=1)
    keep_cols = (grid != -1).any(axis=0)
    return grid[keep_rows][:, keep_cols]


def crop(grid, h, w):
    return grid.view(10, 10)[:h, :w].tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("chain")
    parser.add_argument("flat")
    parser.add_argument("cnn")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", type=int, default=8)
    args = parser.parse_args()
    device = get_device()
    models = {name: TrainedModel(path, device) for name, path in
              (("chain", args.chain), ("flat", args.flat), ("cnn", args.cnn))}
    config = models["chain"].config

    dataset = ReplayBufferDataset(config["buffer_path"])
    train, val, info = split_dataset(dataset, config["buffer_path"], config["seed"],
                                     config["val_fraction"], config["split_dir"])
    train, val, val_comp = apply_holdout(train, val, config, info)
    for model in models.values():
        model.build(train, info)
    data = dataset.data

    # ---- real transitions ------------------------------------------------------
    generator = torch.Generator().manual_seed(1)
    val_index = torch.tensor(val.indices)
    order = val_index[torch.randperm(len(val_index), generator=generator)]
    chosen = []
    for kind, count in KINDS.items():
        t = TRANSFORM_FNS.index(kind)
        hits = order[(data["action_transform"][order] == t)
                     & (data["shape_h"][order] <= MAX_SIDE) & (data["shape_w"][order] <= MAX_SIDE)]
        chosen += hits[:count].tolist()
    batch = rows(data, torch.tensor(chosen))
    with torch.no_grad():
        chain_out = models["chain"].stage.predict(batch)
    predicted = {name: m.predict_grid(batch) for name, m in models.items()}
    colour_probs = chain_out["color_logits"].softmax(-1).cpu()
    mask_probs = chain_out["mask_logits"].sigmoid().cpu()
    transitions = []
    for j, i in enumerate(chosen):
        h, w = int(data["shape_h"][i]), int(data["shape_w"][i])
        truth = data["next_state"][i].long()
        transitions.append({
            "row": i, "h": h, "w": w,
            "action": [int(data["action_colour"][i]), int(data["action_selection"][i]), int(data["action_transform"][i])],
            "names": [COLOUR_FNS[int(data["action_colour"][i])], SELECTION_FNS[int(data["action_selection"][i])],
                      TRANSFORM_FNS[int(data["action_transform"][i])]],
            "input": crop(data["state"][i].long(), h, w),
            "true_colour": int(data["colour"][i]),
            "true_mask": crop(data["selection_mask"][i].long(), h, w),
            "truth": crop(truth, h, w),
            "colour_probs": [round(float(p), 4) for p in colour_probs[j][:11]],
            "mask_probs": [[round(float(v), 3) for v in row] for row in mask_probs[j].view(10, 10)[:h, :w]],
            "pred": {name: crop(predicted[name][j].view(10, 10), h, w) for name in models},
            "exact": {name: bool(torch.equal(predicted[name][j].view(10, 10), truth)) for name in models},
        })

    # ---- one-step tasks ranked by the models --------------------------------------
    challenges, task_ids = one_step_tasks(args.tasks, 0)
    traces = torch.load("data/test-traces.pt", weights_only=False)
    action_of = {}
    for r, (key, example) in enumerate(zip(traces["challenge_key"], traces["example_idx"].tolist())):
        if example == 0 and key not in action_of:
            action_of[key] = [int(traces["action_colour"][r]), int(traces["action_selection"][r]),
                              int(traces["action_transform"][r])]
    tasks = []
    for index in task_ids:
        n = int(challenges["num_train_examples"][index])
        inputs = challenges["train_inputs"][index][:n]
        outputs = challenges["train_outputs"][index][:n]
        key = challenges["keys"][index]
        true = action_of[key]
        true_id = action_index(*true)
        entry = {"key": key, "true_action": true,
                 "train": [{"input": unpad(i.numpy()).tolist(), "output": unpad(o.numpy()).tolist()}
                           for i, o in zip(inputs, outputs)],
                 "test_input": unpad(challenges["test_input"][index].numpy()).tolist(),
                 "test_output": unpad(challenges["solution"][index].numpy()).tolist(), "rank": {}}
        for name in ("chain", "flat", "cnn"):
            scores = model_scores(models[name], inputs, outputs)
            order = torch.argsort(scores, descending=True)
            ranked = (order == true_id).nonzero().item() + 1
            # Actions that give the same outputs as the true one are not wrong; the
            # DSL check decides. Here: where the true action sits, and the top few.
            entry["rank"][name] = {"true_rank": ranked, "top": [
                {"action": ACTIONS[a].tolist(), "log_likelihood": round(float(scores[a]), 2)} for a in order[:8].tolist()]}
        tasks.append(entry)

    # ---- held-out triples per (selection, transform) --------------------------------
    num_sel, num_tr = 6, 18
    ids = triple_ids(data, num_sel, num_tr)
    held = set(json.loads(pathlib.Path(info["holdout_file"]).read_text())["heldout_triples"])
    observed = sorted(set(ids.tolist()))
    matrix = [[{"seen": 0, "heldout": 0} for _ in range(num_tr)] for _ in range(num_sel)]
    for t_id in observed:
        c, rest = divmod(t_id, num_sel * num_tr)
        s, t = divmod(rest, num_tr)
        matrix[s][t]["heldout" if t_id in held else "seen"] += 1
    holdout = {"matrix": matrix, "num_triples": len(observed), "num_heldout": len(held), "colour_fns": 23}

    out = pathlib.Path(args.out)
    out.write_text(json.dumps({"transitions": transitions, "tasks": tasks, "holdout": holdout}))
    print(f"wrote {out}: {len(transitions)} transitions, {len(tasks)} tasks, {len(observed)} triples")


if __name__ == "__main__":
    main()
