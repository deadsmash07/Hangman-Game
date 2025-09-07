#!/usr/bin/env python3
"""
GRU + Interval-1 Hangman Inference Script
For integration with TrexQuant Hangman API

This script provides the predict function for the trained GRU model
"""

import torch
import torch.nn as nn
import numpy as np
import os

class GRUInference:
    """GRU model for Hangman inference"""
    
    def __init__(self, model_path, config):
        self.config = config
        self.cuda = (config['cuda'] and torch.cuda.is_available())
        
        # Initialize model
        self.model = GRUModel(config)
        
        # Load trained model
        self.load_model(model_path)
        
        if self.cuda:
            self.model.cuda()
        
        self.model.eval()
        
        # Character mappings
        self.char_to_id = {chr(97+x): x for x in range(26)}
        self.char_to_id['.'] = 26  # Blank character
        self.id_to_char = {v: k for k, v in self.char_to_id.items()}

    def load_model(self, model_path):
        """Load trained model"""
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=lambda storage, loc: storage)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model from: {model_path}")
        else:
            raise FileNotFoundError(f"Model not found at: {model_path}")

    def predict(self, string, misses):
        """
        Predict next letter for hangman game
        
        Args:
            string: Current word state with dots for missing letters (e.g., "a..le")
            misses: List of previously guessed wrong letters (e.g., ['x', 'y'])
        
        Returns:
            predicted_letter: Next letter to guess
        """
        # Convert string to input tensor
        if self.config['use_embedding']:
            encoded = np.zeros((len(string)))
            for i, c in enumerate(string):
                if c == '.':
                    encoded[i] = 26  # Blank character
                else:
                    encoded[i] = self.char_to_id[c]
            inputs = np.array(encoded)[None, :]
            inputs = torch.from_numpy(inputs).long()
        else:
            encoded = np.zeros((len(string), 27))  # 26 letters + blank
            for i, c in enumerate(string):
                if c == '.':
                    encoded[i][26] = 1  # Blank character
                else:
                    encoded[i][self.char_to_id[c]] = 1
            inputs = np.array(encoded)[None, :, :]
            inputs = torch.from_numpy(inputs).float()

        # Encode missed characters
        miss_encoded = np.zeros(26)
        for c in misses:
            if c in self.char_to_id:
                miss_encoded[self.char_to_id[c]] = 1
        miss_encoded = np.array(miss_encoded)[None, :]
        miss_encoded = torch.from_numpy(miss_encoded).float()

        input_lens = np.array([len(string)])
        input_lens = torch.from_numpy(input_lens).long()

        if self.cuda:
            inputs = inputs.cuda()
            miss_encoded = miss_encoded.cuda()
            input_lens = input_lens.cuda()

        # Forward pass
        with torch.no_grad():
            output = self.model(inputs, input_lens, miss_encoded)
            probs = nn.functional.softmax(output, dim=1)
            output = output.detach().cpu().numpy()[0]
            probs = probs.detach().cpu().numpy()[0]

        # Filter out already guessed letters and letters already in the word
        filtered_probs = []
        for i in range(26):
            char = chr(97 + i)
            if char not in misses and char not in string:
                filtered_probs.append(probs[i])
            else:
                filtered_probs.append(0.0)
        
        # Normalize probabilities
        if sum(filtered_probs) > 0:
            filtered_probs = [p/sum(filtered_probs) for p in filtered_probs]
        else:
            # Fallback: return most frequent letter not yet guessed
            for i in range(26):
                char = chr(97 + i)
                if char not in misses and char not in string:
                    filtered_probs[i] = 1.0
                    break

        # Return letter with highest probability
        predicted_idx = np.argmax(filtered_probs)
        return chr(97 + predicted_idx)

class GRUModel(nn.Module):
    """GRU model architecture (same as training)"""
    
    def __init__(self, config):
        super(GRUModel, self).__init__()
        
        self.rnn_name = config['rnn']
        self.input_dim = config['vocab_size'] + 1
        self.hidden_dim = config['hidden_dim'] 
        self.num_layers = config['num_layers']
        self.embed_dim = config['embedding_dim']
        self.output_dim = config['vocab_size']

        # Character embeddings
        if config['use_embedding']:
            self.use_embedding = True
            self.embedding = nn.Embedding(self.input_dim, self.embed_dim)
        else:
            self.use_embedding = False
            
        # Linear layers
        in_features = config['miss_linear_dim'] + self.hidden_dim*2
        mid_features = config['output_mid_features']
        self.linear1_out = nn.Linear(in_features, mid_features)
        self.relu = nn.ReLU()
        self.linear2_out = nn.Linear(mid_features, self.output_dim)

        # Miss character projection
        self.miss_linear = nn.Linear(config['vocab_size'], config['miss_linear_dim'])        
        
        # Bidirectional GRU
        self.encoder = nn.GRU(
            input_size=self.embed_dim if self.use_embedding else self.input_dim, 
            hidden_size=self.hidden_dim, 
            num_layers=self.num_layers,
            dropout=config['dropout'],
            bidirectional=True, 
            batch_first=True
        )

    def forward(self, x, x_lens, miss_chars):
        """Forward pass through GRU"""
        if self.use_embedding:
            x = self.embedding(x)
            
        batch_size, seq_len, _ = x.size()
        x = torch.nn.utils.rnn.pack_padded_sequence(x, x_lens.cpu(), batch_first=True, enforce_sorted=False)
        
        output, hidden = self.encoder(x)
        
        # Extract final hidden state
        hidden = hidden.view(self.num_layers, 2, -1, self.hidden_dim)
        hidden = hidden[-1]
        hidden = hidden.permute(1, 0, 2)
        hidden = hidden.contiguous().view(hidden.shape[0], -1)

        # Process missed characters
        miss_chars = self.miss_linear(miss_chars)
        
        # Combine GRU output with miss characters
        concatenated = torch.cat((hidden, miss_chars), dim=1)
        
        # Final prediction
        return self.linear2_out(self.relu(self.linear1_out(concatenated)))

# Configuration for inference
INFERENCE_CONFIG = {
    'cuda': True,
    'use_embedding': True,
    'embedding_dim': 256,
    'hidden_dim': 1024,
    'output_mid_features': 512,
    'miss_linear_dim': 512,
    'num_layers': 4,
    'dropout': 0.3,
    'rnn': 'GRU',
    'vocab_size': 26
}

def create_gru_predictor(model_path):
    """Create GRU predictor instance"""
    return GRUInference(model_path, INFERENCE_CONFIG)

# Example usage for integration with hangman API
if __name__ == '__main__':
    # Example usage
    model_path = "/workspace/checkpoints/GRU_4_1024_26/best_GRU_4_1024_26.pth"
    
    try:
        predictor = create_gru_predictor(model_path)
        
        # Test prediction
        test_word = "a..le"  # "apple" with 'p' missing
        test_misses = ['x', 'y']  # Previously guessed wrong letters
        
        prediction = predictor.predict(test_word, test_misses)
        print(f"Prediction for '{test_word}' with misses {test_misses}: {prediction}")
        
    except FileNotFoundError:
        print("Model not found. Please train the model first using gru_interval1_training.py")
