"""
ARC Gymnasium environment that plays nicely with the new `ARCActionSpace`.

Highlights
──────────
* works with **either** `mode="factorized"` (Dict) or `mode="joint"` (Discrete)
* one action gives one next grid; the target never chooses among outcomes
* the reward is `reward.step_outcome` (overlap‑based, with step / shape /
  no-change / one-colour penalties and a completion bonus); its constants are
  `reward.RewardConfig`
* independent RNG via `np.random.default_rng`
"""

from __future__ import annotations

import json
import copy
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np

from action_space import ARCActionSpace
from dsl.utils.padding import pad_grid, unpad_grid
from reward import RewardConfig, step_outcome
from reward import maximum_overlap as _maximum_overlap  # noqa: F401  (dreamer's post/tests import it from here)

# ───────────────────────────────────────────────────────────────────── #
#  Render (human mode only)
# ───────────────────────────────────────────────────────────────────── #
import matplotlib.pyplot as plt
from matplotlib import colors

# canonical ARC colour‑map  (‑1 is white)
_ARC_CMAP = colors.ListedColormap(
    [
        "#FFFFFF", "#000000", "#0074D9", "#FF4136", "#2ECC40",
        "#FFDC00", "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25",
        "#39CCCC"  # New distant color added
    ]
)


# ───────────────────────────────────────────────────────────────────── #
# Utility functions
# ───────────────────────────────────────────────────────────────────── #
def _extract_grids(raw: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (input_grid, output_grid) as NumPy arrays."""
    try: 
        return np.array(raw["input"], dtype=np.int8), np.array(raw["output"], dtype=np.int8)
    except:
        print(f"Failed to extract grids from {raw}")
        raise ValueError("Invalid input/output grids in JSON data.")


# ───────────────────────────────────────────────────────────────────── #
# Main environment
# ───────────────────────────────────────────────────────────────────── #
class ARCEnv(gym.Env):
    metadata = {"render_modes": []}  # reserved

    # ------------------------------- #
    # Construction
    # ------------------------------- #
    def __init__(
        self,
        challenges_json: str | Path,
        solutions_json: str | Path,
        *,
        action_space: ARCActionSpace,
        canvas_size: int = 10,
        step_penalty: int = 1,
        shape_penalty: int = 1,
        no_change_penalty: int = 5,
        trunc_penalty: int = 100,
        completion_bonus: int = 25,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        # Canvas size
        self._canvas_shape = (canvas_size, canvas_size)

        # RNG
        self._rng = np.random.default_rng(seed)

        # Load challenge corpus
        self._challenges: Dict[str, Any] = json.load(open(challenges_json))
        self._solutions = json.load(open(solutions_json))
        self._keys: Tuple[str, ...] = tuple(self._challenges)

        # Spaces
        self.action_space: ARCActionSpace = action_space
        H = W = canvas_size
        # -1 is the padding fill value (dsl/utils/padding.py) and 10 is the
        # extra "distant" colour introduced by new_colour_10/colour_10
        # (see _ARC_CMAP below, and ColorSelector.num_colours in dsl/colour.py) —
        # low=0/high=9 would misreport the actual value range of self.state.
        self.observation_space = gym.spaces.Box(
            low=-1, high=10, shape=(H, W, 2), dtype=np.int8
        )

        # Reward hyper-parameters (the formula is in reward.py)
        self.reward_config = RewardConfig(
            step_penalty=step_penalty,
            shape_penalty=shape_penalty,
            no_change_penalty=no_change_penalty,
            trunc_penalty=trunc_penalty,
            completion_bonus=completion_bonus,
        )

        # exposed vars
        self.state: np.ndarray | None = None
        self.info: Dict[str, Any] | None = None

    # ------------------------------- #
    # Private helpers
    # ------------------------------- #
    def _sample_challenge(
        self,
        key: str | None = None,
        min_examples: int | None = None,
        index: int | None = None
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Sample a (input, target, key) tuple.
        - If key is None, choose one at random (subject to min_examples).
        - If key is given, force that challenge (error if missing or too few examples).
        - If index is given, pick self._challenges[key]['train'][index] (error if OOB).
        - Otherwise pick a random train example.
        """
        # 1) filter by min_examples
        viable_keys = self._keys
        if min_examples is not None:
            viable_keys = [
                k for k in viable_keys
                if len(self._challenges[k]["train"]) >= min_examples
            ]
            if not viable_keys:
                raise ValueError(
                    f"No challenges have at least {min_examples} examples."
                )

        # 2) resolve key
        if key is None:
            key = self._rng.choice(viable_keys)
        else:
            if key not in self._challenges:
                raise KeyError(f"Challenge key '{key}' not found.")
            if min_examples is not None and len(self._challenges[key]["train"]) < min_examples:
                raise ValueError(
                    f"Challenge '{key}' has only "
                    f"{len(self._challenges[key]['train'])} examples,"
                    f" fewer than required {min_examples}."
                )

        # 3) pick the specific or a random pair
        train_set = self._challenges[key]["train"]
        if index is not None:
            if not (0 <= index < len(train_set)):
                raise IndexError(
                    f"Index {index} out of range for challenge '{key}'"
                    f" (size {len(train_set)})."
                )
            pair = train_set[index]
        else:
            pair = self._rng.choice(train_set)

        inp, out = _extract_grids(pair)
        return inp, out, key

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Dict[str, Any] | None = None
    ):
        """
        Reset env.  options may include:
          - 'key': a specific challenge key
          - 'min_examples': require at least that many train examples
          - 'index': pick the train example at that index
        """
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        forced_key = None
        min_examples = None
        index = None
        if options:
            forced_key   = options.get("key", None)
            min_examples = options.get("min_examples", None)
            index        = options.get("index", None)

        inp, out, key = self._sample_challenge(
            key=forced_key,
            min_examples=min_examples,
            index=index
        )

        # build padded state: channel 0 = input, channel 1 = target
        grid = np.zeros(
            (*self.observation_space.shape[:2], 2),
            dtype=np.int8
        )
        grid[..., 0] = pad_grid(inp, self._canvas_shape)
        grid[..., 1] = pad_grid(out, self._canvas_shape)

        self.state = grid
        self.info = {
            "key":         key,
            "actions":     [],
            "action_desc": [],
            "num_actions": 0,
            "solved":      False,
        }
        return self.state, {}
    
    def external_reset(
        self,
        grid: np.ndarray,
        *,
        seed: int | None = None
    ):
        """
        Reset env with an externally provided padded grid.
        
        Parameters
        ----------
        grid : np.ndarray
            Pre-padded grid of shape (canvas_size, canvas_size, 2) where:
            - grid[..., 0] is the input grid
            - grid[..., 1] is the target grid
        seed : int | None, optional
            Seed parameter (accepted but ignored for compatibility)
        
        Returns
        -------
        state : np.ndarray
            The provided grid (same as input)
        info : dict
            Empty dict (for compatibility with gym interface)
        """
        # Validate grid shape
        expected_shape = (*self._canvas_shape, 2)
        if grid.shape != expected_shape:
            raise ValueError(
                f"Grid shape {grid.shape} does not match expected shape {expected_shape}"
            )
        
        # Validate grid dtype and values
        if not np.issubdtype(grid.dtype, np.integer):
            raise ValueError("Grid must have integer dtype")
        if grid.min() < -1 or grid.max() >  10:
            raise ValueError(f"Grid values must be in range [-1, 10], max_value={grid.max()}, min_value={grid.min()}")

        # Set the provided grid as state
        self.state = grid.astype(np.int8)
        
        # Initialize info dict
        self.info = {
            "key":         "random",
            "actions":     [],
            "action_desc": [],
            "num_actions": 0,
            "solved":      False,
        }
        
        return self.state, {}
    
    def render(self, *, mode: str = "human"):
        """
        Visualises **before**, **mask**, **after**, **target** and (inset) the
        **chosen colour**.  Call *after* step().
        """
        if mode != "human":
            raise NotImplementedError("Only mode='human' is supported.")
        if not hasattr(self, "_last_render"):
            print("Nothing to render yet — run step first.")
            return

        import matplotlib.pyplot as plt
        from matplotlib import colors as mcolors

        # ── ARC colour map ─────────────────────────────────────────── #
        cmap = _ARC_CMAP

        data    = self._last_render
        before  = data["before"]
        after   = data["after"]
        target  = data["target"]
        mask    = data["mask"]
        colour  = data["colour"]
        desc    = data["action_str"]
        reward  = data["reward"]
        key     = self.info.get("key", "-")            #  ←  challenge key

        # ── layout: 1×4 grid … colour is an inset above the mask ───── #
        fig, axes = plt.subplots(1, 4, figsize=(12, 5))
        titles = ["Before", "Mask", "After", "Target"]

        def _show_grid(ax, grid, title):
            ax.imshow(grid, cmap=cmap, vmin=-1, vmax=10)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(title, fontsize=9)

        _show_grid(axes[0], before,  titles[0])

        # ── MASK panel ─────────────────────────────────────────────────── #
        axes[1].imshow(mask.astype(int), cmap="gray", vmin=0, vmax=1)
        axes[1].set_xticks([]); axes[1].set_yticks([])

        # --- title + colour swatch packed side-by-side ------------------- #
        from matplotlib.offsetbox import TextArea, DrawingArea, HPacker, AnchoredOffsetbox
        import matplotlib.patches as mpatches

        # 1) the title text
        title_box = TextArea("Mask given selected color:", textprops=dict(size=9))

        # 2) the little square showing the selected colour
        side = 12                       # pixels; change if you want it bigger/smaller
        swatch_da = DrawingArea(side, side, 0, 0)
        swatch_da.add_artist(
            mpatches.Rectangle((0, 0), side, side,
                            facecolor=cmap(colour+1), edgecolor="0.3", linewidth=0.5)
        )

        # 3) pack them horizontally with a tiny gap
        packed = HPacker(children=[title_box, swatch_da],
                        align="center", pad=0, sep=4)

        # 4) anchor the whole pack centred over the axes
        anch = AnchoredOffsetbox(loc='upper center',
                                child=packed,
                                pad=0.,  frameon=False,
                                bbox_to_anchor=(0.5, 1.101),   # x, y in axes coords
                                bbox_transform=axes[1].transAxes,
                                borderpad=0.)
        axes[1].add_artist(anch)


        _show_grid(axes[2], after,   titles[2])
        _show_grid(axes[3], target,  titles[3])

        # ── global title (action, reward and challenge key) ─────────── #
        fig.suptitle(f"{desc}   |   Reward {reward:+.1f}   |   Challenge {key}",
                    fontsize=11, y=0.97)

        plt.tight_layout()
        plt.show()

    def apply_action(self, colour_fn, select_fn, transform_fn, current_grid: np.ndarray,) -> np.ndarray:
        """
        Apply a single action to the current grid.

        Parameters
        ----------
        colour_fn : callable
            Function to determine the colour to apply.
        select_fn : callable
            Function to create a selection mask.
        transform_fn : callable
            Function to transform the grid.
        current_grid : np.ndarray
            The current grid state, shape (canvas_size, canvas_size, 2).

        Returns
        -------
        next_grid : np.ndarray
            The resulting grid after applying the action.
        """
        # Get the colour, selection mask, and next grid
        colour = colour_fn(current_grid)
        sel_mask = select_fn(current_grid, colour)
        next_grid = transform_fn(current_grid, sel_mask)

        return colour, sel_mask, next_grid
    
    def step(self, action):
        assert self.state is not None, "Call reset() before step()."
        prev_inp = unpad_grid(self.state[..., 0])
        target   = unpad_grid(self.state[..., 1])

        # ---------- decode the action ------------------------------------ #
        colour_fn, select_fn, transform_fn = self.action_space.decode(action)
        colour, sel_mask, next_grid = self.apply_action(
            colour_fn, select_fn, transform_fn, prev_inp
        )

        # ---------- reward, termination, truncation (reward.py) ----------- #
        reward, terminated, truncated = step_outcome(
            prev_inp, next_grid, target, self.reward_config
        )

        # ---------- bookkeeping ----------------------------------------- #
        self.info["actions"].append(action)
        self.info["action_desc"].append(self.action_space.action_to_str(action))
        self.info["num_actions"] += 1
        self.info["solved"] = terminated
        # Surface what apply_action() already computed so callers (e.g. the
        # buffer/challenge generators) don't need to recompute colour/mask
        # by re-running apply_action() themselves after step().
        self.info["colour"] = colour
        self.info["selection_mask"] = sel_mask

        # ---------- build new observation -------------------------------- #
        obs = np.zeros_like(self.state)
        obs[..., 0] = pad_grid(next_grid, self._canvas_shape)
        obs[..., 1] = self.state[..., 1]        # keep target
        self.state = obs

        # ---------- store data for render() ----------------------------- #
        self._last_render = {
            "before":   prev_inp,
            "after":    next_grid,
            "target":   target,
            "mask":     sel_mask,
            "colour":   colour,
            "action_str": self.action_space.action_to_str(action),
            "reward":   reward,
        }

        return obs, reward, terminated, truncated, copy.deepcopy(self.info)
    
    # ───────────────────────────────────────────────────────────────── #
    #  Batch-testing a fixed action sequence
    # ───────────────────────────────────────────────────────────────── #
    def evaluate_sequence(
        self,
        challenge_key: str,
        actions: list[int] | np.ndarray,
        *,
        render: bool = True,
        exclude: Iterable[int] = (),
        include: Iterable[int] | None = None,
        stepwise: bool = False,
        include_test: bool = True,
    ):
        """
        Execute `actions` on *all* grids of `challenge_key`: the train pairs
        and, unless `include_test` is False, the test pair (last index).

        Parameters
        ----------
        challenge_key : str
            Key present in ``self._challenges``.
        actions : list[int] | np.ndarray
            Sequence of actions, already encoded for ``self.action_space``.
        render : bool, default True
            If True, draw a single figure that stacks
            **before → after → target** for every grid.

        Returns
        -------
        results : list[dict]
            One entry per grid with keys::
                before   – original input grid  (unpadded)
                after    – grid after all actions (unpadded)
                target   – ground-truth output grid (unpadded)
                reward   – cumulative reward over the sequence
                solved   – bool, whether final grid == target
                pair_idx – position within the challenge set
        """
        exclude = set(exclude)
        include = None if include is None else set(include)

        if challenge_key not in self._challenges:
            raise KeyError(f"Unknown challenge key: {challenge_key}")
        
        # gather every (input, output) pair – train *and* test. The test pair
        # carries only its input in the challenges file; its output is in the
        # solutions file, so the pair is assembled here. It comes last, at
        # index len(train).
        pairs = list(self._challenges[challenge_key]["train"])
        test = self._challenges[challenge_key].get("test")
        if include_test and test and challenge_key in self._solutions:
            pairs.append({"input": test["input"], "output": self._solutions[challenge_key]})

        # assert each element is a dict with "input" and "output" keys
        for pair in pairs:
            if not isinstance(pair, dict) or "input" not in pair or "output" not in pair:
                raise ValueError(f"Invalid pair format: {pair}")

        results: list[dict] = []

        # save & restore RNG state so we do not disturb reproducibility
        rng_state = self._rng.__getstate__()

        for pair_idx, pair in enumerate(pairs):
            if pair_idx in exclude: # skip excluded pairs
                continue
            if include is not None and pair_idx not in include:
                continue
            inp, tgt = _extract_grids(pair)

            # --- initialise env state to this pair ---------------------- #
            grid = np.zeros((*self.observation_space.shape[:2], 2), dtype=np.int8)
            grid[..., 0] = pad_grid(inp, self._canvas_shape)
            grid[..., 1] = pad_grid(tgt, self._canvas_shape)
            self.state = grid
            self.info = {
                "key": challenge_key,
                "actions": [],
                "action_desc": [],
                "num_actions": 0,
                "solved": False,
            }

            # --- roll through the fixed sequence ----------------------- #
            terminated = truncated = False
            total_reward = 0.0
            for a in actions:
                if terminated or truncated:
                    break
                _, r, terminated, truncated, _ = self.step(a)
                total_reward += r
                if stepwise:
                    self.render()

            results.append(
                dict(
                    before=inp,
                    after=unpad_grid(self.state[..., 0]),
                    target=tgt,
                    reward=total_reward,
                    solved=terminated,
                    pair_idx=pair_idx,
                )
            )

        # restore RNG
        self._rng.__setstate__(rng_state)

        # ---------------------------------------------------------------- #
        # Optional summary figure
        # ---------------------------------------------------------------- #
        if render:
            import matplotlib.pyplot as plt

            n = len(results)
            fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
            if n == 1:          # ensure 2-D indexability
                axes = axes.reshape(1, 3)

            for row, res in enumerate(results):
                for col, (title, img) in enumerate(
                    [("Before", res["before"]),
                     ("After",  res["after"]),
                     ("Target", res["target"])]
                ):
                    ax = axes[row, col]
                    ax.imshow(img, cmap=_ARC_CMAP, vmin=-1, vmax=10)
                    ax.set_xticks([]); ax.set_yticks([])
                    if row == 0:
                        ax.set_title(title, fontsize=9)

                # annotate row with reward / success
                axes[row, 1].set_ylabel(
                    f"Pair {row} | R={res['reward']:+.1f}"
                    f" | {'✓' if res['solved'] else '✗'}",
                    rotation=0, ha="right", va="center", fontsize=8
                )

            plt.tight_layout()

            # save the figure to a file
            fig.savefig(f"solvers/renders/solver_{challenge_key}.png", dpi=150, bbox_inches="tight")

            # check for success in all pairs
            all_solved = all(res["solved"] for res in results)
            if all_solved:
                pass
            else:
                print("Some pairs were not solved. Check the output.")
                for res in results:
                    if not res["solved"]:
                        print(f"Pair {res['pair_idx']} failed with reward {res['reward']:.1f}")

        return results

