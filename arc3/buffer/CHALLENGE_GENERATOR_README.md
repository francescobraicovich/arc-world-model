# Challenge Generator - Summary

## Files Created

1. **`buffer/challenge_generator.py`** - Main challenge generation script
2. **`buffer/challenge_generator_config.yaml`** - Configuration file

## What It Does

The challenge generator creates synthetic ARC-style challenges by:

1. **Generating random action sequences** using the same logic as `rb_generator_factorized.py`
   - Actions are sampled with constraints (non-collapsing, must change grid)
   - Sequence length follows Poisson distribution (configurable lambda)

2. **Creating multiple examples per challenge**
   - For each action sequence, generates a unique 8-character hex key (e.g., "007bbfb7")
   - Samples number of training examples from Poisson(3), clipped to [2, 6]
   - Applies the same action sequence to N+1 different random grids
   - Last grid becomes the test example, others are training examples

3. **Splitting into train/test sets**
   - Each challenge goes to EITHER training OR test set (no overlap)
   - Default 80/20 split (configurable)

4. **Saving to JSON files**
   - `training-challenges.json` - Training challenges with input/output pairs
   - `training-solutions.json` - Solutions for training test cases
   - `test-challenges.json` - Test challenges with input/output pairs
   - `test-solutions.json` - Solutions for test test cases

## Output Format

### Challenges JSON Structure
```json
{
  "007bbfb7": {
    "train": [
      {
        "input": [[0, 7, 7], [7, 7, 7], [0, 7, 7]],
        "output": [[0, 0, 0, 0, 7, 7], ...]
      },
      ...
    ],
    "test": [
      {
        "input": [[7, 0, 7], [7, 0, 7], [7, 7, 0]]
      }
    ]
  }
}
```

### Solutions JSON Structure
```json
{
  "007bbfb7": [[[7, 0, 7, 7, 0, 7], ...]]
}
```

## Configuration Parameters

- `buffer_size`: Total number of challenges to generate (default: 100)
- `canvas_size`: Maximum grid dimension (default: 10)
- `seed`: Random seed for reproducibility (default: 42)
- `random_grid_h_lambda`: Mean height for Poisson-sampled grids (default: 5)
- `random_grid_w_lambda`: Mean width for Poisson-sampled grids (default: 5)
- `random_num_colors`: Max colors in random grids (default: 10)
- `random_lambda_poisson`: Mean action sequence length (default: 7.0)
- `train_test_split`: Fraction for training set (default: 0.8)

## Usage

```bash
python buffer/challenge_generator.py
```

Output files are saved to `buffer/data/`:
- `training-challenges.json`
- `training-solutions.json`
- `test-challenges.json`
- `test-solutions.json`

## Verification Results

✅ All challenge keys are unique 8-character hexadecimal strings
✅ No overlap between training and test sets
✅ Training examples per challenge follow Poisson(3) clipped to [2, 6]
✅ Each challenge has exactly 1 test example
✅ Grids are saved as nested Python lists (JSON-compatible)
✅ All grids are unpadded (no padding values in output)
✅ `canvas_size` and `random_num_colors` genuinely bound grid size/colour
  count (previously dead config parameters; grids were silently capped at
  4x4 and 4 colours regardless of config)
✅ No train/test pair has output == input (previously ~17% of pairs were
  degenerate: a program validated only on its own plan grid is often a
  no-op on a different random grid, e.g. a `colour_7`-selecting action does
  nothing to a grid that never contains colour 7 -- each example is now
  resampled until the program actually changes it, and the whole challenge
  is regenerated if that can't be found within a retry budget)
✅ Generation is seeded end-to-end (`seed` in the config), including grid
  sampling and action-space sampling, not just Python's `random` module

## Key Differences from `rb_generator_factorized.py`

- **No intermediate transitions** - Only stores initial and final grids
- **No padding** - All grids are unpadded before saving
- **No statistical metadata** - No shape, color count, etc.
- **Challenge structure** - Multiple examples per action sequence
- **JSON output** - Instead of PyTorch .pt files
- **Train/test split** - Automatically splits challenges
