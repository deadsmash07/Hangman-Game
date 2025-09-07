#!/bin/bash

# GRU + Interval-1 Training Script for Vast.ai
# This script trains the GRU model with Interval-1 strategy on Vast.ai

echo "🚀 Starting GRU + Interval-1 Hangman Training on Vast.ai..."
echo "Expected performance: 69.36% accuracy"
echo "Training time: ~4-5 hours on GPU"
echo "Memory optimized for 16GB disk limit"
echo ""

# Run setup script first
echo "Running Vast.ai setup..."
python setup_vast_ai.py

# Check if dataset exists in Vast.ai structure
if [ ! -f "/workspace/data/dataset/words_250000_train.txt" ]; then
    echo "❌ Error: /workspace/data/dataset/words_250000_train.txt not found!"
    echo "Please upload your dataset to /workspace/data/dataset/"
    exit 1
fi

if [ ! -f "/workspace/data/dataset/words_not_contained.txt" ]; then
    echo "❌ Error: /workspace/data/dataset/words_not_contained.txt not found!"
    echo "Please upload your test dataset to /workspace/data/dataset/"
    exit 1
fi

# Verify PyTorch installation (as per Vast.ai docs)
echo "Verifying PyTorch installation..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU device: {torch.cuda.get_device_name(0)}')
else:
    print('WARNING: CUDA not available!')
"

# Run training
echo "Starting training..."
python gru_interval1_training.py

echo ""
echo "✅ Training completed!"
echo "Best model saved to: /workspace/checkpoints/GRU_4_1024_26/best_GRU_4_1024_26.pth"
echo "Loss plots saved to: /workspace/plots/GRU_4_1024_26/"
echo ""
echo "📥 Download your model from /workspace/checkpoints/ before stopping the instance!"
echo ""
echo "To test the model locally, run:"
echo "python gru_hangman_integration.py"
