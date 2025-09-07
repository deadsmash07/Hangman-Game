#!/usr/bin/env python3
"""
Test script for GRU inference functionality
Tests the trained model on sample hangman scenarios
"""

import os
import sys
import numpy as np

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gru_interval1_inference import GRUInference, INFERENCE_CONFIG

def test_gru_inference():
    """Test GRU inference on sample hangman scenarios"""
    print("🧪 Testing GRU Inference")
    print("=" * 30)
    
    # Find model path
    model_path = None
    possible_paths = [
        "best_GRU_4_1024.pth",
        "checkpoints/GRU_4_1024_26/best_GRU_4_1024_26.pth",
        "/workspace/checkpoints/GRU_4_1024_26/best_GRU_4_1024_26.pth"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if not model_path:
        print("❌ No trained model found!")
        print("Please train the model first using: python gru_interval1_training.py")
        return
    
    print(f"📁 Using model: {model_path}")
    
    try:
        # Initialize GRU predictor
        predictor = GRUInference(model_path, INFERENCE_CONFIG)
        print("✅ GRU model loaded successfully!")
        
        # Test cases
        test_cases = [
            {
                "word": "a..le",  # "apple" with 'p' missing
                "misses": ['x', 'y'],
                "expected": "p",
                "description": "Apple with 'p' missing"
            },
            {
                "word": "h.llo",  # "hello" with 'e' missing
                "misses": ['a', 'i'],
                "expected": "e",
                "description": "Hello with 'e' missing"
            },
            {
                "word": "c.t",  # "cat" with 'a' missing
                "misses": ['b', 'd'],
                "expected": "a",
                "description": "Cat with 'a' missing"
            },
            {
                "word": "....",  # 4-letter word, all missing
                "misses": [],
                "expected": "s",  # Most common first letter for 4-letter words
                "description": "4-letter word, all missing"
            },
            {
                "word": "t..e",  # "time" or "tale" etc.
                "misses": ['a', 'o'],
                "expected": "i",  # Should predict 'i' for "time"
                "description": "T?E pattern"
            }
        ]
        
        print(f"\n🎯 Testing {len(test_cases)} scenarios:")
        print("-" * 50)
        
        correct_predictions = 0
        
        for i, case in enumerate(test_cases, 1):
            word = case["word"]
            misses = case["misses"]
            expected = case["expected"]
            description = case["description"]
            
            try:
                prediction = predictor.predict(word, misses)
                is_correct = prediction == expected
                
                if is_correct:
                    correct_predictions += 1
                    status = "✅"
                else:
                    status = "❌"
                
                print(f"{i}. {description}")
                print(f"   Word: {word}, Misses: {misses}")
                print(f"   Predicted: '{prediction}', Expected: '{expected}' {status}")
                print()
                
            except Exception as e:
                print(f"{i}. {description}")
                print(f"   Word: {word}, Misses: {misses}")
                print(f"   Error: {e}")
                print()
        
        accuracy = correct_predictions / len(test_cases)
        print(f"📊 Test Results:")
        print(f"Correct predictions: {correct_predictions}/{len(test_cases)}")
        print(f"Accuracy: {accuracy:.2f} ({accuracy*100:.1f}%)")
        
        if accuracy >= 0.6:
            print("🎉 Model is working well!")
        elif accuracy >= 0.4:
            print("⚠️  Model needs improvement")
        else:
            print("❌ Model may have issues")
            
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Please check that the model file exists and is valid.")

def test_model_architecture():
    """Test that the model architecture matches training"""
    print("\n🏗️  Testing Model Architecture")
    print("=" * 30)
    
    try:
        from gru_interval1_inference import GRUModel
        
        # Create model with same config as training
        model = GRUModel(INFERENCE_CONFIG)
        
        print("✅ Model architecture created successfully!")
        print(f"   RNN type: {model.rnn_name}")
        print(f"   Hidden dim: {model.hidden_dim}")
        print(f"   Num layers: {model.num_layers}")
        print(f"   Embedding dim: {model.embed_dim}")
        print(f"   Use embedding: {model.use_embedding}")
        
        # Test forward pass with dummy data
        import torch
        
        batch_size = 2
        seq_len = 5
        vocab_size = 26
        
        # Create dummy input
        if INFERENCE_CONFIG['use_embedding']:
            inputs = torch.randint(0, 27, (batch_size, seq_len))  # 26 letters + blank
        else:
            inputs = torch.randn(batch_size, seq_len, 27)
        
        input_lens = torch.tensor([seq_len, seq_len])
        miss_chars = torch.randn(batch_size, vocab_size)
        
        # Forward pass
        with torch.no_grad():
            output = model(inputs, input_lens, miss_chars)
        
        print(f"✅ Forward pass successful!")
        print(f"   Input shape: {inputs.shape}")
        print(f"   Output shape: {output.shape}")
        print(f"   Expected output shape: ({batch_size}, {vocab_size})")
        
        if output.shape == (batch_size, vocab_size):
            print("✅ Output shape is correct!")
        else:
            print("❌ Output shape is incorrect!")
            
    except Exception as e:
        print(f"❌ Error testing architecture: {e}")

if __name__ == '__main__':
    print("🚀 GRU + Interval-1 Inference Test")
    print("=" * 50)
    
    # Test model architecture
    test_model_architecture()
    
    # Test inference
    test_gru_inference()
    
    print("\n" + "=" * 50)
    print("✅ Testing complete!")
