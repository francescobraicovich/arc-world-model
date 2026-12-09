"""
Rewards for data v2, computed from the stored grids when the data is loaded (docs/PLAN.md, 7.1 and 7.2).

The data files hold no reward: a transition's reward is `reward.step_outcome(state, next_state, target)`, so changing a
constant or the formula (a new `REWARD_VERSION`) needs no regeneration. Computing it costs a few tens of microseconds a row;
`load_with_rewards` caches the result next to the data, keyed by the reward constants.
"""
from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from reward import RewardConfig, step_outcome

PAD = -1


def _shape(padded: np.ndarray):
    valid = padded != PAD
    return int(valid.any(axis=1).sum()), int(valid.any(axis=0).sum())


def _reward_chunk(args):
    state, next_state, target, config = args
    n = len(state)
    reward = np.empty(n, dtype=np.float32)
    terminated = np.empty(n, dtype=bool)
    truncated = np.empty(n, dtype=bool)
    for i in range(n):
        h, w = _shape(state[i])
        th, tw = _shape(target[i])
        reward[i], terminated[i], truncated[i] = step_outcome(state[i, :h, :w], next_state[i, :h, :w], target[i, :th, :tw], config)
    return reward, terminated, truncated


def compute_rewards(data: Dict[str, torch.Tensor], config: RewardConfig = RewardConfig(), workers: int = 1,
                    chunk: int = 20000) -> Dict[str, torch.Tensor]:
    """`reward` (float32), `terminated` and `truncated` (bool) for every row of a data v2 dict."""
    state, next_state, target = (data[k].numpy() for k in ("state", "next_state", "target_state"))
    jobs = [(state[i:i + chunk], next_state[i:i + chunk], target[i:i + chunk], config) for i in range(0, len(state), chunk)]
    if workers > 1 and len(jobs) > 1:
        with Pool(workers) as pool:
            parts = pool.map(_reward_chunk, jobs)
    else:
        parts = [_reward_chunk(job) for job in jobs]
    return {"reward": torch.from_numpy(np.concatenate([p[0] for p in parts])),
            "terminated": torch.from_numpy(np.concatenate([p[1] for p in parts])),
            "truncated": torch.from_numpy(np.concatenate([p[2] for p in parts]))}


def load_with_rewards(path, config: RewardConfig = RewardConfig(), workers: int = 1, cache: bool = True) -> Dict[str, torch.Tensor]:
    """The data file as a dict, plus `reward`, `terminated`, `truncated` and `done` (float32, terminated or truncated).

    The rewards are cached in <path>.rewards.pt together with the constants they were computed with, and recomputed when
    those differ from `config` or when the data file is newer than the cache.
    """
    path = Path(path)
    data = torch.load(path, weights_only=True)
    cache_path = path.with_name(path.stem + ".rewards.pt")
    wanted = json.dumps(config.manifest(), sort_keys=True)
    rewards: Optional[dict] = None
    if cache and cache_path.exists() and cache_path.stat().st_mtime >= path.stat().st_mtime:
        stored = torch.load(cache_path, weights_only=True)
        if stored["config"] == wanted and len(stored["reward"]) == len(data["state"]):
            rewards = stored
    if rewards is None:
        rewards = compute_rewards(data, config, workers)
        if cache:
            torch.save({**rewards, "config": wanted}, cache_path)
    data.update({k: rewards[k] for k in ("reward", "terminated", "truncated")})
    data["done"] = (data["terminated"] | data["truncated"]).float()
    return data
