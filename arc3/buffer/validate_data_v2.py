"""
Checks on a data v2 file (docs/PLAN.md, step 3), each one a way the file could be wrong without raising anything.

    python -m buffer.validate_data_v2 buffer/data/v2/slice            # reads slice.pt and slice.manifest.json

* schema        columns, dtypes, equal lengths, padding of the four grids agrees, values in range
* replay        stored rows re-executed in the DSL: colour, selection mask and next grid must agree exactly (0% disagreement)
* environment   stored rows replayed through `ARCEnv.external_reset` + `step`: next grid, reward, terminated and truncated
                agree with `reward.step_outcome` applied to the stored grids
* trajectories  success rows chain to the target and reach it only at the end; negative rows never reach the target, never
                follow a truncating row, start from the success path's state, and leave it by a different outcome
* depths        `pruned_depth` recomputed from the recorded program; `within_two` consistent with it
* splits        no re-ARC or real-ARC task in two splits, no (start, target) pair in two splits, split lists as in the tasks file
* manifest      reward version and constants, action-space fingerprint
Exits with status 1 if any check fails; writes <path>.validation.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from action_space import ARCActionSpace                                          # noqa: E402
from buffer.data_v2 import CATEGORIES, COLUMN_DTYPES, FORMAT, GRID_COLUMNS, KINDS, SPLITS, load_rearc_tasks, _path  # noqa: E402
from buffer.interpreter import Interpreter, grid_hash, same_grid                 # noqa: E402
from buffer.rewards import _reward_chunk, _shape                                 # noqa: E402
from buffer.trajectories import prune, shortest_within_two                       # noqa: E402
from env import ARCEnv                                                           # noqa: E402
from reward import REWARD_VERSION, RewardConfig                                  # noqa: E402


def unpadded(padded: np.ndarray) -> np.ndarray:
    h, w = _shape(padded)
    return padded[:h, :w]


class Report:
    def __init__(self):
        self.checks = {}

    def add(self, name: str, passed: bool, detail=None):
        self.checks[name] = {"passed": bool(passed), "detail": detail}
        print(("PASS " if passed else "FAIL ") + name + ("" if detail is None else f"  {detail}"), flush=True)

    @property
    def ok(self) -> bool:
        return all(c["passed"] for c in self.checks.values())


def check_schema(data, manifest, report):
    n = len(data["state"])
    problems = []
    for name, dtype in COLUMN_DTYPES.items():
        if name not in data:
            problems.append(f"missing {name}")
        elif data[name].dtype != dtype:
            problems.append(f"{name} is {data[name].dtype}")
        elif len(data[name]) != n:
            problems.append(f"{name} has {len(data[name])} rows")
    extra = sorted(set(data) - set(COLUMN_DTYPES))
    if extra:
        problems.append(f"unexpected columns {extra}")
    if "reward" in data or "done" in data:
        problems.append("a reward or done column is stored")
    if not problems:
        valid = data["state"] != -1
        if not torch.equal(valid, data["next_state"] != -1):
            problems.append("state and next_state are padded differently")
        if not torch.equal(valid, data["selection_mask"] != -1):
            problems.append("selection_mask is padded differently from state")
        for name in GRID_COLUMNS:
            if data[name].min() < -1 or data[name].max() > 10:
                problems.append(f"{name} has values outside -1..10")
        if int(data["selection_mask"].max()) > 1:
            problems.append("selection_mask is not 0/1")
    report.add("schema", not problems, problems or f"{n} rows, {len(COLUMN_DTYPES)} columns")


def check_replay(data, interp, indices, report):
    disagreements = Counter()
    for i in indices:
        state = unpadded(data["state"][i].numpy())
        action = (int(data["action_colour"][i]), int(data["action_selection"][i]), int(data["action_transform"][i]))
        out = interp.run(state, action)
        if out is None:
            disagreements["dsl raised"] += 1
            continue
        colour, mask, nxt = out
        h, w = state.shape
        if colour != int(data["colour"][i]):
            disagreements["colour"] += 1
        if not np.array_equal(mask.astype(np.int8), data["selection_mask"][i].numpy()[:h, :w]):
            disagreements["mask"] += 1
        if not np.array_equal(nxt, data["next_state"][i].numpy()[:h, :w]):
            disagreements["next grid"] += 1
    report.add("replay in the DSL", not disagreements,
               f"{len(indices)} rows, disagreements {dict(disagreements) or 0}")


def check_environment(data, interp, indices, config, challenges, solutions, report):
    space = ARCActionSpace(preset=interp.preset, mode="factorized")
    env = ARCEnv(challenges, solutions, action_space=space, canvas_size=data["state"].shape[-1])
    sample = {k: data[k][indices].numpy() for k in ("state", "next_state", "target_state")}
    reward, terminated, truncated = _reward_chunk((sample["state"], sample["next_state"], sample["target_state"], config))
    mismatches = Counter()
    for j, i in enumerate(indices):
        env.external_reset(np.stack([data["state"][i].numpy(), data["target_state"][i].numpy()], axis=-1))
        obs, r, term, trunc, _ = env.step({"colour": int(data["action_colour"][i]), "selection": int(data["action_selection"][i]),
                                           "transform": int(data["action_transform"][i])})
        if not np.array_equal(unpadded(obs[..., 0]), unpadded(sample["next_state"][j])):
            mismatches["next grid"] += 1
        if abs(r - float(reward[j])) > 1e-3:
            mismatches["reward"] += 1
        if bool(term) != bool(terminated[j]):
            mismatches["terminated"] += 1
        if bool(trunc) != bool(truncated[j]):
            mismatches["truncated"] += 1
    report.add("environment agrees with step_outcome on the stored grids", not mismatches,
               f"{len(indices)} rows, mismatches {dict(mismatches) or 0}")


def check_trajectories(data, interp, group_ids, config, prune_samples, report):
    ids = data["group_id"].numpy()
    order = np.lexsort((data["step_index"].numpy(), data["trajectory_id"].numpy()))
    by_group = defaultdict(list)
    wanted = set(group_ids)
    for row in order:
        if ids[row] in wanted:
            by_group[ids[row]].append(row)
    problems, pruned_checked = Counter(), 0
    for gid in group_ids:
        rows = by_group[gid]
        trajectories = defaultdict(list)
        for row in rows:
            trajectories[int(data["trajectory_id"][row])].append(row)
        success = [t for t in trajectories.values() if int(data["kind"][t[0]]) == 0]
        if len(success) != 1:
            problems["groups without exactly one success trajectory"] += 1
            continue
        success = success[0]
        grid = lambda column, row: unpadded(data[column][row].numpy())
        target = grid("target_state", success[0])
        depth = len(success)
        if any(int(data["depth"][r]) != depth for r in rows):
            problems["depth field != success length"] += 1
        if any(int(data["step_index"][r]) != p for p, r in enumerate(success)):
            problems["success step_index"] += 1
        if any(int(data["step_distance_to_target"][r]) != depth - p for p, r in enumerate(success)):
            problems["success step_distance_to_target"] += 1
        for p in range(depth - 1):
            if not same_grid(grid("next_state", success[p]), grid("state", success[p + 1])):
                problems["success rows do not chain"] += 1
            if same_grid(grid("next_state", success[p]), target):
                problems["success reaches the target early"] += 1
        if not same_grid(grid("next_state", success[-1]), target):
            problems["success does not reach the target"] += 1
        states = [grid("state", r) for r in success]
        for trajectory in trajectories.values():
            first = trajectory[0]
            kind = KINDS[int(data["kind"][first])]
            if kind == "success":
                continue
            branch = int(data["branch_step"][first])
            if (kind == "walk") != (branch == 0) or not 0 <= branch < depth:
                problems["negative kind and branch_step disagree"] += 1
                continue
            if int(data["step_index"][first]) != branch:
                problems["negative step_index does not start at branch_step"] += 1
            if not same_grid(grid("state", first), states[branch]):
                problems["negative does not start from the success state"] += 1
            if same_grid(grid("next_state", first), grid("next_state", success[branch])):
                problems["negative's first outcome equals the success outcome"] += 1
            if len(trajectory) > depth - branch:
                problems["negative longer than the horizon"] += 1
            for p, row in enumerate(trajectory):
                nxt = grid("next_state", row)
                if same_grid(nxt, target):
                    problems["negative reaches the target"] += 1
                if p + 1 < len(trajectory):
                    if not same_grid(nxt, grid("state", trajectory[p + 1])):
                        problems["negative rows do not chain"] += 1
                    if nxt.min() == nxt.max():
                        problems["row after a truncating row"] += 1
        pruned = int(data["pruned_depth"][success[0]])
        within_two = int(data["within_two"][success[0]])
        if pruned > depth or pruned < 1:
            problems["pruned_depth out of range"] += 1
        if pruned <= 2 and within_two != 1:
            problems["within_two should be 1 when pruned_depth <= 2"] += 1
        if pruned_checked < prune_samples:
            pruned_checked += 1
            program = [(int(data["action_colour"][r]), int(data["action_selection"][r]), int(data["action_transform"][r])) for r in success]
            if len(prune(interp, states[0], program, target)) != pruned:
                problems["pruned_depth differs when recomputed"] += 1
    report.add("trajectories and depth fields", not problems,
               f"{len(group_ids)} groups, {pruned_checked} pruned_depth recomputed, problems {dict(problems) or 0}")


def check_within_two(data, interp, report, recheck):
    first = ((data["kind"] == 0) & (data["step_index"] == 0)).nonzero().flatten().tolist()
    certified = [i for i in first if int(data["within_two"][i]) == 0][:recheck]
    wrong = 0
    for i in certified:
        if shortest_within_two(interp, unpadded(data["state"][i].numpy()), unpadded(data["target_state"][i].numpy())):
            wrong += 1
    report.add("within_two = 0 rechecked exhaustively", wrong == 0, f"{len(certified)} pairs, {wrong} wrong")


def check_splits(data, manifest, cfg, report):
    category, split, task = data["category"], data["split"], data["task_id"]
    tasks = manifest["tasks"]
    problems = []
    rearc_split = defaultdict(set)
    for c in ("rearc", "arc_train"):
        mask = category == CATEGORIES.index(c)
        for sp, t in zip(split[mask].tolist(), task[mask].tolist()):
            rearc_split[sp].add(tasks[t])
    for a in range(3):
        for b in range(a + 1, 3):
            shared = rearc_split[a] & rearc_split[b]
            if shared:
                problems.append(f"{len(shared)} tasks in both {SPLITS[a]} and {SPLITS[b]}")
    listed = load_rearc_tasks(cfg)["tasks"]
    for sp, name in enumerate(SPLITS):
        stray = rearc_split[sp] - set(listed[name])
        if stray and not (name == "test" and stray <= set(tasks[len(sum(listed.values(), [])):])):
            problems.append(f"{len(stray)} {name} tasks are not in the tasks file's {name} list")
    pairs = defaultdict(set)
    for ph, sp in set(zip(data["pair_hash"].tolist(), split.tolist())):
        pairs[ph].add(sp)
    clashes = sum(len(s) > 1 for s in pairs.values())
    if clashes:
        problems.append(f"{clashes} (start, target) pairs sit in more than one split")
    first = (data["kind"] == 0) & (data["step_index"] == 0)
    starts = defaultdict(set)
    for row in first.nonzero().flatten().tolist():
        starts[grid_hash(unpadded(data["state"][row].numpy()))].add(int(split[row]))
    shared_starts = sum(len(s) > 1 for s in starts.values())
    report.add("splits are disjoint by task and by (start, target) pair", not problems,
               problems or f"tasks per split {{{', '.join(f'{SPLITS[k]}: {len(v)}' for k, v in sorted(rearc_split.items()))}}}; "
                           f"{shared_starts} of {len(starts)} start grids appear in more than one split (not an error: the pair differs)")


def check_manifest(manifest, interp, report):
    problems = []
    if manifest.get("format") != FORMAT:
        problems.append(f"format {manifest.get('format')}")
    if manifest["reward"]["version"] != REWARD_VERSION or manifest["reward"]["config"] != RewardConfig().manifest():
        problems.append("reward version or constants differ from reward.py")
    if manifest["reward"]["stored"]:
        problems.append("manifest says rewards are stored")
    if manifest["action_space"]["fingerprint"] != interp.manifest()["fingerprint"]:
        problems.append("action-space fingerprint differs from the current preset")
    report.add("manifest matches the code", not problems, problems or f"reward {REWARD_VERSION}, action space {manifest['action_space']['fingerprint']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("path", help="data file without the .pt extension")
    parser.add_argument("--rows", type=int, default=3000, help="rows replayed in the DSL and in the environment")
    parser.add_argument("--groups", type=int, default=2000, help="groups whose structure is checked")
    parser.add_argument("--prune-groups", type=int, default=300)
    parser.add_argument("--within-two-recheck", type=int, default=0, help="stored within_two = 0 pairs to recheck (about 15 s each)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--challenges", default=str(PROJECT_ROOT / "data" / "challenges.json"))
    parser.add_argument("--solutions", default=str(PROJECT_ROOT / "data" / "solutions.json"))
    args = parser.parse_args()

    base = Path(args.path)
    data = torch.load(_path(base, ".pt"), weights_only=True)
    manifest = json.loads(_path(base, ".manifest.json").read_text())
    cfg = manifest["config"]
    interp = Interpreter(cfg["action_preset"])
    rng = np.random.default_rng(args.seed)
    n = len(data["state"])
    rows = rng.choice(n, size=min(args.rows, n), replace=False)
    group_ids = rng.choice(np.unique(data["group_id"].numpy()), size=min(args.groups, len(np.unique(data["group_id"].numpy()))), replace=False)

    report = Report()
    check_schema(data, manifest, report)
    check_manifest(manifest, interp, report)
    check_replay(data, interp, rows, report)
    check_environment(data, interp, rows, RewardConfig(), args.challenges, args.solutions, report)
    check_trajectories(data, interp, [int(g) for g in group_ids], RewardConfig(), args.prune_groups, report)
    check_splits(data, manifest, cfg, report)
    if args.within_two_recheck:
        check_within_two(data, interp, report, args.within_two_recheck)
    _path(base, ".validation.json").write_text(json.dumps(report.checks, indent=1))
    print("ALL CHECKS PASSED" if report.ok else "SOME CHECKS FAILED")
    sys.exit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
