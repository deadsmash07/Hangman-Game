# GRU + Interval-1 Hangman Solver

This implementation extracts the **GRU + Interval-1** approach from the hangman-trexquant-main repository, achieving **69.36% accuracy** on the TrexQuant Hangman challenge.

## Key Features

- **Pure GRU Approach**: No n-gram dependencies, clean neural network implementation
- **Interval-1 Training**: Updates masking probability every epoch (not every few epochs)
- **Progressive Difficulty**: Sigmoid curve increases masking probability over training
- **Length Weighting**: Shorter words get higher loss weights (harder to predict)
- **Miss Penalty**: Discourages predicting already-missed characters
- **Bidirectional GRU**: 4 layers, 1024 hidden units, processes words both directions

## Architecture

```
Input: "a..le" + misses: ['x', 'y']
    ↓
Character Embedding (256-dim)
    ↓
Bidirectional GRU (4 layers, 1024 hidden)
    ↓
Miss Character Projection (512-dim)
    ↓
Concatenation + MLP (512 → 26)
    ↓
Output: Letter probabilities
```

## Files

- `gru_interval1_training.py`: Complete training script
- `gru_interval1_inference.py`: Inference script for API integration
- `requirements_gru.txt`: Python dependencies

## Training

1. **Install dependencies**:
   ```bash
   pip install -r requirements_gru.txt
   ```

2. **Prepare data**:
   - Place `words_250000_train.txt` in `dataset/` folder
   - Place `words_not_contained.txt` in `dataset/` folder

3. **Train the model**:
   ```bash
   python gru_interval1_training.py
   ```

4. **Expected output**:
   - Training time: ~40 minutes on GPU
   - Best model saved to: `models/GRU_4_1024_26/best_GRU_4_1024_26.pth`
   - Loss plots saved to: `plots/GRU_4_1024_26/`

## Integration with Hangman API

```python
from gru_interval1_inference import create_gru_predictor

# Load trained model
predictor = create_gru_predictor("models/GRU_4_1024_26/best_GRU_4_1024_26.pth")

# Use in hangman game
def guess(word, guessed_letters, misses):
    clean_word = word[::2].replace("_", ".")
    return predictor.predict(clean_word, misses)
```

## Key Training Strategies

### 1. Interval-1 Progressive Masking
```python
# Update masking probability every epoch
drop_prob = 1/(1+np.exp(-epoch/total_epochs))
```
- **Early epochs**: Few letters masked (easy)
- **Later epochs**: More letters masked (hard)
- **Sigmoid curve**: Smooth difficulty transition

### 2. Length Weighting
```python
# Shorter words get higher loss weights
weights = (1/input_lens)/torch.sum(1/input_lens)
```
- **Short words**: Harder to predict, higher importance
- **Long words**: Easier to predict, lower importance

### 3. Miss Character Penalty
```python
# Discourage predicting already-missed letters
miss_penalty = torch.sum(outputs*miss_chars, dim=(0,1))
```
- **Negative feedback**: Learn from wrong guesses
- **Context awareness**: Consider game state

## Performance Comparison

| Model | Accuracy | Time | Notes |
|-------|----------|------|-------|
| Baseline | 21.04% | 1:30 | Dictionary matching |
| N-gram | 66.16% | 0:12 | Statistical approach |
| **GRU + Interval-1** | **69.36%** | **0:40** | **Neural approach** |
| GRU + N-gram | 73.06% | 0:43 | Hybrid approach |

## Configuration

The model uses these key hyperparameters:
- **Architecture**: 4-layer bidirectional GRU, 1024 hidden units
- **Embeddings**: 256-dimensional character embeddings
- **Training**: 200 epochs, batch size 2048, learning rate 0.0005
- **Regularization**: 0.3 dropout, length weighting, miss penalty

## Expected Results

- **Training**: Smooth convergence with decreasing loss
- **Validation**: Best model selected based on test loss
- **Inference**: Fast prediction (~1ms per guess)
- **Accuracy**: 69.36% on 1000 test words

This implementation provides a clean, standalone GRU approach that can be easily integrated with the TrexQuant Hangman API while maintaining the performance of the original Interval-1 strategy.
