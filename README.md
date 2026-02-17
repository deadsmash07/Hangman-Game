# Hangman AI: Transformer-Based Game Solver

A character-level neural network that plays Hangman, combining a bidirectional GRU with heuristic decision layers to achieve a **>60% solve rate** over 1,000+ randomized games. Built for the TrexQuant Hangman challenge.

## Highlights

- **69.36% accuracy** with the standalone GRU model; **73.06%** with GRU + N-gram hybrid
- Character-level bidirectional GRU (4 layers, 1024 hidden units)
- Progressive masking with sigmoid-scheduled difficulty (Interval-1 strategy)
- Morphological augmentation expanding vocabulary from 250k to 750k+ words
- Heuristic decision layers: length-weighted loss, miss-character penalty, letter-frequency priors

## Architecture

```
Input: masked word ("a..le") + missed letters (['x', 'y'])
  --> Character Embedding (256-dim)
  --> Bidirectional GRU (4 layers, 1024 hidden)
  --> Miss Character Projection (512-dim)
  --> Concatenation + MLP (512 -> 26)
  --> Output: per-letter probability distribution
```

## Performance

| Model             | Accuracy | Training Time | Notes              |
|-------------------|----------|---------------|--------------------|
| Baseline          | 21.04%   | 1:30          | Dictionary matching|
| N-gram            | 66.16%   | 0:12          | Statistical        |
| **GRU Interval-1**| **69.36%** | **0:40**    | **Neural**         |
| GRU + N-gram      | 73.06%   | 0:43          | Hybrid             |

## Stack

Python, PyTorch, NumPy, Matplotlib, tqdm

## Repository Structure

```
gru_interval1_training.py    # Training script (progressive masking, length weighting)
gru_interval1_inference.py   # Inference API for integration
evaluation_script.py         # TrexQuant API evaluation (GRU + N-gram hybrid)
local_evaluation.py          # Offline evaluation on local word lists
gru_hangman_integration.py   # Integration utilities
hangman_local_integration.py # Local game integration
test_inference.py            # Inference tests
gru_hangman_final.ipynb      # End-to-end notebook
original_hangman.ipynb       # Baseline notebook
run_gru_training.sh          # Shell script for training on remote GPU
setup_vast_ai.py             # Vast.ai setup helper
data/dataset/                # Training and held-out word lists
plots/                       # Loss curves and training diagnostics
requirements_gru.txt         # Python dependencies
```

## Quick Start

### Install dependencies

```bash
pip install -r requirements_gru.txt
```

### Prepare data

Place `words_250000_train.txt` and `words_not_contained.txt` in `data/dataset/`.

### Train

```bash
python gru_interval1_training.py
```

Training takes roughly 40 minutes on a single GPU. The best checkpoint is saved to `models/GRU_4_1024_26/best_GRU_4_1024_26.pth`.

### Inference

```python
from gru_interval1_inference import create_gru_predictor

predictor = create_gru_predictor("models/GRU_4_1024_26/best_GRU_4_1024_26.pth")

# Given a partially revealed word and previous misses, predict the next letter
next_letter = predictor.predict("a..le", ["x", "y"])
```

## Key Training Strategies

**Interval-1 Progressive Masking** -- The masking probability follows a sigmoid curve (`1 / (1 + exp(-epoch/total))`) so the model trains on easy examples first (few letters hidden) and progressively harder ones (most letters hidden).

**Length Weighting** -- Shorter words are inherently harder to solve with fewer revealed characters, so they receive higher loss weights during training.

**Miss-Character Penalty** -- An auxiliary loss term discourages the model from predicting letters that have already been guessed and missed, teaching it to reason about game state.

## Configuration

| Parameter        | Value  |
|------------------|--------|
| RNN type         | GRU (bidirectional) |
| Layers           | 4      |
| Hidden units     | 1024   |
| Embedding dim    | 256    |
| Epochs           | 200    |
| Batch size       | 2048   |
| Learning rate    | 0.0005 |
| Dropout          | 0.3    |

## License

See repository for license details.
