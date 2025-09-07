#!/usr/bin/env python3
"""
GRU + Interval-1 Hangman Training Script
Extracted from hangman-trexquant-main/deeplearning/

This script trains a GRU model with Interval-1 strategy (updating masking probability every epoch)
Expected performance: 69.36% accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import yaml
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import pickle
import collections
import gc

# Set random seeds for reproducibility
np.random.seed(7)
torch.manual_seed(7)

# Configuration for GRU + Interval-1
CONFIG = {
    'dataset': '/workspace/data/dataset/',
    'models': '/workspace/checkpoints/',
    'plots': '/workspace/plots/',
    'pickle': '/workspace/pickle/',
    'cuda': True,
    'test_per_epoch': 0,
    'test_every_epoch': 200,
    'print_per_epoch': 3,
    'save_every': 25,  # Reduced to save space on vast.ai
    'plot_every': 25,  # Reduced to save space on vast.ai
    'resume': True,
    'lr': 0.0005,
    'drop_uniform': False,
    'reset_after': 1,  # Interval-1: update every epoch
    'vocab_size': 26,
    'min_len': 3,
    'rnn': 'GRU',
    'use_embedding': True,
    'embedding_dim': 256,
    'hidden_dim': 1024,
    'output_mid_features': 512,
    'miss_linear_dim': 512,
    'num_layers': 4,
    'dropout': 0.3,
    'batch_size': 2048,
    'epochs': 200,
    'num_workers': 2  # Reduced for vast.ai compatibility
}

# Extra vocabulary for blank character
extra_vocab = 1

def filter_and_encode(word, vocab_size, min_len, char_to_id):
    """Encode word into one-hot representation"""
    word = word.strip().lower()
    if len(word) < min_len:
        return None, None, None

    encoding = np.zeros((len(word), vocab_size + extra_vocab))
    chars = {k: [] for k in range(vocab_size)}

    for i, c in enumerate(word):
        idx = char_to_id[c]
        chars[idx].append(i)
        encoding[i][idx] = 1

    return encoding, [x for x in chars.values() if len(x)], set(list(word))

def batchify_words(batch, vocab_size, using_embedding):
    """Convert batch of words to padded tensors"""
    total_seq = len(batch)
    if using_embedding:
        max_len = max([len(x) for x in batch])
        final_batch = []
        for word in batch:
            if max_len != len(word):
                zero_vec = vocab_size * np.ones((max_len - word.shape[0]))
                word = np.concatenate((word, zero_vec), axis=0)
            final_batch.append(word)
        return np.array(final_batch)
    else:
        max_len = max([x.shape[0] for x in batch])
        final_batch = []
        for word in batch:
            if max_len != word.shape[0]:
                zero_vec = np.zeros((max_len - word.shape[0], vocab_size + extra_vocab))
                word = np.concatenate((word, zero_vec), axis=0)
            final_batch.append(word)
        return np.array(final_batch)

class WordDataset(Dataset):
    """Dataset with Interval-1 progressive masking strategy"""
    
    def __init__(self, mode, config):
        self.mode = mode
        self.vocab_size = config['vocab_size']
        self.blank_vec = np.zeros((1, self.vocab_size + extra_vocab))
        self.blank_vec[0, self.vocab_size] = 1
        self.cur_epoch = 0
        self.total_epochs = config['epochs']
        
        self.char_to_id = {chr(97+x): x for x in range(self.vocab_size)}
        self.char_to_id['BLANK'] = self.vocab_size
        self.id_to_char = {v: k for k, v in self.char_to_id.items()}
        
        self.drop_uniform = config['drop_uniform']
        self.use_embedding = config['use_embedding']
        self.min_len = config['min_len']
        
        if mode == 'train':
            filename = config['dataset'] + "words_250000_train.txt"
        else:
            filename = config['dataset'] + "words_not_contained.txt"

        pkl_path = config['pickle'] + mode + '_input_dump.pkl'
        if os.path.exists(pkl_path):
            with open(pkl_path, 'rb') as f:
                self.final_encoded = pickle.load(f)
        else:
            corpus = []
            with open(filename, 'r') as f:
                corpus = f.readlines()

            self.final_encoded = []
            for i, word in enumerate(corpus):
                encoding, unique_pos, chars = filter_and_encode(word, self.vocab_size, self.min_len, self.char_to_id)
                if encoding is not None:
                    self.final_encoded.append((encoding, unique_pos, chars))

            with open(pkl_path, 'wb') as f:
                pickle.dump(self.final_encoded, f)

        print("Length of " + mode + " dataset:", len(self.final_encoded))

    def update_epoch(self, epoch):
        """Interval-1: Update masking probability every epoch"""
        self.cur_epoch = epoch

    def __len__(self):
        return len(self.final_encoded)

    def __getitem__(self, idx):
        word, unique_pos, chars = self.final_encoded[idx]
        
        all_chars = list(self.char_to_id.keys())
        all_chars.remove('BLANK')
        all_chars = set(all_chars)

        # Interval-1: Progressive masking with sigmoid curve
        drop_prob = 1/(1+np.exp(-self.cur_epoch/self.total_epochs))
        num_to_drop = np.random.binomial(len(unique_pos), drop_prob)
        if num_to_drop == 0:
            num_to_drop = 1

        if self.drop_uniform:
            to_drop = np.random.choice(len(unique_pos), num_to_drop, replace=False)
        else:
            prob = [1/len(x) for x in unique_pos]
            prob_norm = [x/sum(prob) for x in prob]
            to_drop = np.random.choice(len(unique_pos), num_to_drop, p=prob_norm, replace=False)

        drop_idx = []
        for char_group in to_drop:
            drop_idx += unique_pos[char_group]
        
        target = np.clip(np.sum(word[drop_idx], axis=0), 0, 1)
        assert(target[self.vocab_size] == 0)
        target = target[:-1]
        
        input_vec = np.copy(word) 
        input_vec[drop_idx] = self.blank_vec
        
        if self.use_embedding:
            input_vec = np.argmax(input_vec, axis=1)
        
        not_present = np.array(sorted(list(all_chars - chars)))
        num_misses = np.random.randint(0, 10)
        miss_chars = np.random.choice(not_present, num_misses)
        miss_chars = list(set([self.char_to_id[x] for x in miss_chars]))
        
        miss_vec = np.zeros((self.vocab_size))
        miss_vec[miss_chars] = 1
        
        return input_vec, target, miss_vec

class WordDataLoader(DataLoader):
    def __init__(self, mode, config):
        self.dataset = WordDataset(mode, config)
        collate_fn = lambda batch: WordDataLoader.collate_fn(batch, config['vocab_size'], config['use_embedding'])
        super(WordDataLoader, self).__init__(self.dataset, batch_size=config['batch_size'], shuffle=True, num_workers=config['num_workers'], collate_fn=collate_fn)

    def update_dataset(self, epoch):
        """Interval-1: Update dataset every epoch"""
        self.dataset.update_epoch(epoch)
    
    @staticmethod
    def collate_fn(batch, vocab_size, use_embedding):
        lens = np.array([len(x[0]) for x in batch]) 
        inputs = batchify_words([x[0] for x in batch], vocab_size, use_embedding)
        labels = np.array([x[1] for x in batch])
        miss_chars = np.array([x[2] for x in batch])
        return inputs, labels, miss_chars, lens

class GRUModel(nn.Module):
    """GRU model for Hangman prediction"""
    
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

        # Optimizer
        self.optimizer = optim.Adam(self.parameters(), lr=config['lr'])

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

    def calculate_loss(self, model_out, labels, input_lens, miss_chars, use_cuda):
        """Calculate loss with length weighting and miss penalty"""
        outputs = nn.functional.log_softmax(model_out, dim=1)
        # Miss penalty: discourage predicting already-missed characters
        miss_penalty = torch.sum(outputs*miss_chars, dim=(0,1))/outputs.shape[0]
        
        input_lens = input_lens.float()
        # Length weighting: shorter words get higher weights
        weights_orig = (1/input_lens)/torch.sum(1/input_lens).unsqueeze(-1)
        weights = torch.zeros((weights_orig.shape[0], 1))    
        weights[:, 0] = weights_orig

        if use_cuda:
            weights = weights.cuda()
        
        # Main loss with length weighting
        loss_func = nn.BCEWithLogitsLoss(weight=weights, reduction='sum')
        actual_penalty = loss_func(model_out, labels)
        return actual_penalty, miss_penalty

    def save_model(self, is_best, epoch, train_loss, test_loss, rnn_name, layers, hidden_dim, models_dir):
        """Save model checkpoint"""
        if is_best:
            filename = os.path.join(models_dir, 'best_' + '_'.join([rnn_name, str(layers), str(hidden_dim)]) + '.pth')
        else:
            filename = os.path.join(models_dir, str(epoch) + '_' + '_'.join([rnn_name, str(layers), str(hidden_dim)]) + '.pth')

        torch.save({
            'epoch': epoch,
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_loss': train_loss,
            'test_loss': test_loss,
        }, filename)
        print("Saved model:", filename)
        
        # Clean up old checkpoints to save space
        if not is_best:
            self._cleanup_old_checkpoints(models_dir, epoch)

    def _cleanup_old_checkpoints(self, models_dir, current_epoch):
        """Remove old checkpoints to save space on vast.ai"""
        try:
            files = os.listdir(models_dir)
            for file in files:
                # Keep only best model and recent checkpoints
                if file.startswith(('0_', '5_', '10_', '15_', '20_', '25_', '30_', '35_', '40_', '45_', '50_')) and not file.startswith('best_'):
                    file_path = os.path.join(models_dir, file)
                    if os.path.exists(file_path):
                        os.remove(file_path)
                        print(f"Cleaned up old checkpoint: {file}")
        except Exception as e:
            print(f"Cleanup warning: {e}")

class GRUTrainer:
    """GRU + Interval-1 Trainer"""
    
    def __init__(self, config):
        self.config = config
        self.cuda = (config['cuda'] and torch.cuda.is_available())
        
        # Create directories
        for dir_name in ['models', 'plots', 'pickle']:
            if not os.path.exists(config[dir_name]):
                os.makedirs(config[dir_name])
        
        # Architecture name
        self.arch_name = '_'.join([config['rnn'], str(config['num_layers']), str(config['hidden_dim']), str(config['vocab_size'])])
        print("Architecture:", self.arch_name)
        
        # Update paths
        self.config['models'] = os.path.join(config['models'], self.arch_name)
        self.config['plots'] = os.path.join(config['plots'], self.arch_name)
        
        # Create model-specific directories
        for dir_name in ['models', 'plots']:
            if not os.path.exists(self.config[dir_name]):
                os.makedirs(self.config[dir_name])
        
        # Initialize model and data loaders
        self.model = GRUModel(config)
        if self.cuda:
            self.model.cuda()
        
        self.train_loader = WordDataLoader('train', config)
        self.test_loader = WordDataLoader('test', config)
        
        # Training parameters
        self.total_epochs = config['epochs']
        self.test_every = config['test_every_epoch']
        self.print_per = config['print_per_epoch']
        self.save_every = config['save_every']
        self.plot_every = config['plot_every']
        
        self.train_losses, self.test_losses = [], []

    def train(self):
        """Train GRU with Interval-1 strategy"""
        self.model.train()
        
        print_range = list(np.linspace(0, len(self.train_loader), self.print_per + 2, dtype=np.uint32)[1:-1])
        
        for epoch in range(1, self.total_epochs + 1):
            epoch_loss = 0.0
            pbar = tqdm(total=len(self.train_loader), desc='Epoch [%i/%i]' % (epoch, self.total_epochs), ncols=100)

            for i, (inputs, labels, miss_chars, input_lens) in enumerate(self.train_loader):
                if self.config['use_embedding']:
                    inputs = torch.from_numpy(inputs).long()
                else:
                    inputs = torch.from_numpy(inputs).float()

                labels = torch.from_numpy(labels).float()
                miss_chars = torch.from_numpy(miss_chars).float()
                input_lens = torch.from_numpy(input_lens).long()

                if self.cuda:
                    inputs = inputs.cuda()
                    labels = labels.cuda()
                    miss_chars = miss_chars.cuda()
                    input_lens = input_lens.cuda()

                # Forward pass
                self.model.optimizer.zero_grad()
                outputs = self.model(inputs, input_lens, miss_chars)
                loss, miss_penalty = self.model.calculate_loss(outputs, labels, input_lens, miss_chars, self.cuda)
                loss.backward()
                self.model.optimizer.step()

                epoch_loss += loss.item()

                # Update progress bar
                if i in print_range and epoch == 1:
                    pbar.set_description('Epoch [%i/%i], Loss=%.4f' % (epoch, self.total_epochs, epoch_loss / i))
                elif i in print_range and epoch > 1:
                    pbar.set_description('Epoch [%i/%i], Loss=%.4f, Avg.L=%.4f, MissL=%.4f' % (
                        epoch, self.total_epochs, epoch_loss / i, np.mean(np.array([x[0] for x in self.train_losses])), miss_penalty))
                pbar.update()

                # Memory cleanup every 100 batches
                if i % 100 == 0:
                    gc.collect()
                    if self.cuda:
                        torch.cuda.empty_cache()

            # Interval-1: Update dataset every epoch
            if epoch % self.config['reset_after'] == 0:
                self.train_loader.update_dataset(epoch)

            # Store training loss
            self.train_losses.append((epoch_loss / len(self.train_loader), epoch))

            # Save model
            if epoch % self.save_every == 0:
                self.model.save_model(False, epoch, self.train_losses, self.test_losses,
                                    self.model.rnn_name, self.model.num_layers, self.model.hidden_dim, self.config['models'])

            # Test model
            if epoch % 5 == 0 and epoch < self.test_every:
                self.test(epoch)
                self.model.train()
            elif epoch % self.test_every == 0:
                self.test(epoch)
                self.model.train()
            
            # Plot losses
            if epoch % self.plot_every == 0:
                self.plot_loss_acc(epoch)

            # Memory cleanup after each epoch
            gc.collect()
            if self.cuda:
                torch.cuda.empty_cache()

    def test(self, epoch=None):
        """Test the model"""
        self.model.eval()
        test_loss = 0

        with torch.no_grad():
            for inputs, labels, miss_chars, input_lens in tqdm(self.test_loader, desc='Testing', ncols=100):
                if self.config['use_embedding']:
                    inputs = torch.from_numpy(inputs).long()
                else:
                    inputs = torch.from_numpy(inputs).float()

                labels = torch.from_numpy(labels).float()
                miss_chars = torch.from_numpy(miss_chars).float()
                input_lens = torch.from_numpy(input_lens).long()

                if self.cuda:
                    inputs = inputs.cuda()
                    labels = labels.cuda()
                    miss_chars = miss_chars.cuda()
                    input_lens = input_lens.cuda()

                outputs = self.model(inputs, input_lens, miss_chars)
                loss, miss_penalty = self.model.calculate_loss(outputs, labels, input_lens, miss_chars, self.cuda)
                test_loss += loss.item()

        test_loss /= len(self.test_loader)
        print("Test Loss: %.7f, Miss Penalty: %.7f" % (test_loss, miss_penalty))

        self.test_losses.append((test_loss, epoch))

        # Save best model
        if test_loss == min([x[0] for x in self.test_losses]):
            print("Best new model found!")
            self.model.save_model(True, epoch, self.train_losses, self.test_losses,
                                self.model.rnn_name, self.model.num_layers, self.model.hidden_dim, self.config['models'])

        return test_loss

    def plot_loss_acc(self, epoch):
        """Plot training and test losses"""
        plt.clf()
        fig, ax1 = plt.subplots()

        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.plot([x[1] for x in self.train_losses], [x[0] for x in self.train_losses], color='r', label='Train Loss')
        ax1.plot([x[1] for x in self.test_losses], [x[0] for x in self.test_losses], color='b', label='Test Loss')
        ax1.tick_params(axis='y')
        ax1.legend(loc='upper left')

        fig.tight_layout()
        plt.grid(True)
        plt.legend()
        plt.title(self.arch_name)

        filename = os.path.join(self.config['plots'], 'plot_' + self.arch_name + '_' + str(epoch) + '.png')
        plt.savefig(filename)

def main():
    """Main training function optimized for Vast.ai"""
    print("Starting GRU + Interval-1 training on Vast.ai...")
    print("Expected performance: 69.36% accuracy")
    print("Training time: ~4-5 hours on GPU")
    print("Memory optimized for 16GB disk limit")
    print("Checkpoints saved to /workspace/checkpoints/")
    
    trainer = GRUTrainer(CONFIG)
    trainer.train()
    
    print("Training completed!")
    print("Best model saved to:", trainer.config['models'])
    print("Download your model from /workspace/checkpoints/GRU_4_1024_26/")

if __name__ == '__main__':
    main()
