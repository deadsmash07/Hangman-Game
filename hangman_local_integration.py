#!/usr/bin/env python3
"""
Integration script for GRU + Interval-1 with hangman_local.ipynb approach
This shows how to use the trained model in a Jupyter notebook environment
"""

import os
import collections
import re
import numpy as np
import sys

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gru_interval1_inference import GRUInference, INFERENCE_CONFIG

# Letter order for first guesses based on word length
LETTER_ORDER_DICT = {
    1: ['a', 'i'],
    2: ['a', 'o', 'e', 'i', 'u', 'm', 'b', 'h'],
    3: ['a', 'e', 'o', 'i', 'u', 'y', 'h', 'b', 'c', 'k'],
    4: ['a', 'e', 'o', 'i', 'u', 'y', 's', 'b', 'f'],
    5: ['s', 'e', 'a', 'o', 'i', 'u', 'y', 'h'],
    6: ['e', 'a', 'i', 'o', 'u', 's', 'y'],
    7: ['e', 'i', 'a', 'o', 'u', 's'],
    8: ['e', 'i', 'a', 'o', 'u'],
    9: ['e', 'i', 'a', 'o', 'u'],
    10: ['e', 'i', 'o', 'a', 'u'],
    11: ['e', 'i', 'o', 'a', 'd'],
    12: ['e', 'i', 'o', 'a', 'f'],
    13: ['i', 'e', 'o', 'a'],
    14: ['i', 'e', 'o'],
    15: ['i', 'e', 'a'],
    16: ['i', 'e', 'h'],
    17: ['i', 'e', 'r'],
    18: ['i', 'e', 'a'],
    19: ['i', 'e', 'a'],
    20: ['i', 'e']
}

def build_n_gram(word_list, max_n=5):
    """Build n-gram model from word list"""
    n_grams = {}
    for n in range(1, max_n + 1):
        n_grams[n] = collections.defaultdict(int)
        for word in word_list:
            for i in range(len(word) - n + 1):
                n_grams[n][word[i:i + n]] += 1
    return n_grams

def get_n_gram_prob(n_grams, word, guessed_letters):
    """Get n-gram probabilities for next letter"""
    not_guessed_letters = [i for i in range(26) if chr(97 + i) not in guessed_letters]
    next_letter_count = np.zeros(26, dtype=float)
    
    # Try different n-gram orders (1-5)
    for n in range(1, 6):
        if n in n_grams:
            for i in range(len(word) - n + 1):
                pattern = word[i:i + n]
                if '.' in pattern:
                    # Count occurrences of this pattern
                    total_count = 0
                    for letter_idx in not_guessed_letters:
                        letter = chr(97 + letter_idx)
                        test_pattern = pattern.replace('.', letter)
                        total_count += n_grams[n][test_pattern]
                    
                    if total_count > 0:
                        for letter_idx in not_guessed_letters:
                            letter = chr(97 + letter_idx)
                            test_pattern = pattern.replace('.', letter)
                            next_letter_count[letter_idx] += n_grams[n][test_pattern]
    
    # Normalize probabilities
    if np.sum(next_letter_count) > 0:
        next_letter_count = next_letter_count / np.sum(next_letter_count)
    
    return next_letter_count

class HangmanLocal(object):
    """
    Local hangman game simulator with GRU + N-gram hybrid approach
    Compatible with hangman_local.ipynb interface
    """
    
    def __init__(self, access_token=None, session=None, timeout=None):       
        self.guessed_letters = []
        self.misses = []
        
        # Load dictionary
        full_dictionary_location = "data/dataset/words_250000_train.txt"
        if not os.path.exists(full_dictionary_location):
            full_dictionary_location = "dataset/words_250000_train.txt"
        
        self.full_dictionary = self.build_dictionary(full_dictionary_location)        
        self.full_dictionary_common_letter_sorted = collections.Counter("".join(self.full_dictionary)).most_common()
        
        # Build n-gram model
        print("Building n-gram model...")
        self.n_grams = build_n_gram(self.full_dictionary, max_n=5)
        print("N-gram model built successfully!")
        
        # Load trained GRU model
        model_path = 'best_GRU_4_1024.pth'
        if not os.path.exists(model_path):
            # Try alternative paths
            alt_paths = [
                "checkpoints/GRU_4_1024_26/best_GRU_4_1024_26.pth",
                "/workspace/checkpoints/GRU_4_1024_26/best_GRU_4_1024_26.pth"
            ]
            for alt_path in alt_paths:
                if os.path.exists(alt_path):
                    model_path = alt_path
                    break
        
        if os.path.exists(model_path):
            print(f"Loading GRU model from: {model_path}")
            self.gru_predictor = GRUInference(model_path, INFERENCE_CONFIG)
            print("GRU model loaded successfully!")
            self.use_gru = True
        else:
            print("⚠️  GRU model not found. Using N-gram only.")
            self.gru_predictor = None
            self.use_gru = False
        
        self.current_dictionary = []

    def guess(self, word):
        """
        Hybrid guess function combining GRU + N-gram + heuristics
        Compatible with hangman_local.ipynb interface
        """
        # Clean the word (remove spaces, replace _ with .)
        clean_word = word[::2].replace("_", ".")
        len_word = len(clean_word)
        len_right_letters = len(clean_word) - clean_word.count('.')
        
        # Strategy 1: First guess based on word length
        if len_right_letters == 0 and len_word in LETTER_ORDER_DICT:
            order = LETTER_ORDER_DICT[len_word]
            for letter in order:
                if letter not in self.guessed_letters:
                    return letter
        
        # Strategy 2: Update current dictionary based on pattern matching
        current_dictionary = self.current_dictionary
        new_dictionary = []
        
        for dict_word in current_dictionary:
            if len(dict_word) != len_word:
                continue
            if re.match(clean_word, dict_word):
                new_dictionary.append(dict_word)
        
        self.current_dictionary = new_dictionary
        
        # Strategy 3: N-gram probabilities
        ngram_probs = get_n_gram_prob(self.n_grams, clean_word, self.guessed_letters)
        
        # Strategy 4: GRU model prediction (if available)
        if self.use_gru:
            try:
                best_chars, nn_probs = self.gru_predictor.predict_with_probs(clean_word, self.misses)
                
                # Convert to probability vector
                nn_probs = [p if chr(i+97) not in self.misses and chr(i+97) not in clean_word else 0.0 for i,p in enumerate(nn_probs)]
                nn_probs = [p/sum(nn_probs) if sum(nn_probs) > 0 else 0.0 for p in nn_probs]
            except Exception as e:
                print(f"GRU prediction failed: {e}")
                nn_probs = ngram_probs.tolist()
        else:
            nn_probs = ngram_probs.tolist()
        
        # Strategy 5: Dictionary frequency (if we have matching words)
        dict_probs = np.zeros(26)
        if len(new_dictionary) > 0:
            full_dict_string = "".join(new_dictionary)
            c = collections.Counter(full_dict_string)
            total_chars = sum(c.values())
            for letter, count in c.most_common():
                if letter not in self.guessed_letters and letter not in clean_word:
                    dict_probs[ord(letter) - 97] = count / total_chars
        
        # Strategy 6: Fallback to full dictionary frequency
        if np.sum(dict_probs) == 0:
            for letter, count in self.full_dictionary_common_letter_sorted:
                if letter not in self.guessed_letters and letter not in clean_word:
                    dict_probs[ord(letter) - 97] = 1.0
                    break
        
        # Combine strategies with weights (same as hangman_local.ipynb)
        if self.use_gru:
            # GRU + N-gram + Dictionary
            final_probs = np.array(nn_probs) + ngram_probs + dict_probs
        else:
            # N-gram + Dictionary only
            final_probs = ngram_probs + dict_probs
        
        # Return letter with highest probability
        best_char = chr(final_probs.argmax() + 97)
        return best_char
                
    def build_dictionary(self, dictionary_file_location):
        """Load dictionary from file"""
        text_file = open(dictionary_file_location, "r")
        full_dictionary = text_file.read().splitlines()
        text_file.close()
        return full_dictionary
                    
    def start_game(self, word_to_guess, practice=True, verbose=True):
        """Start a local hangman game"""
        # Reset state
        self.guessed_letters = []
        self.misses = []
        self.current_dictionary = self.full_dictionary

        game_id = 1
        word = "_ " * len(word_to_guess)
        letter_remains = len(word_to_guess)
        tries_remains = 6  # Set a fixed number of tries
        
        if verbose:
            print("Successfully start a new game! Game ID: {0}. # of tries remaining: {1}. Word: {2}.".format(game_id, tries_remains, word))
        
        while tries_remains > 0:
            # Get guessed letter from our hybrid algorithm
            guess_letter = self.guess(word)

            # Append guessed letter to guessed letters
            self.guessed_letters.append(guess_letter)
            if verbose:
                print("Guessing letter: {0}".format(guess_letter))

            if guess_letter in word_to_guess:
                # Replace the underline with the guessed letter
                for i in range(len(word_to_guess)):
                    if word_to_guess[i] == guess_letter:
                        letter_remains -= 1
                        word = word[:2 * i] + guess_letter + word[2 * i + 1:]
                if verbose:
                    print("Successfully guessed letter: {0}. Word: {1}".format(guess_letter, word))
                if letter_remains == 0:
                    if verbose:
                        print("Successfully finished game: {0}".format(game_id))
                    return True
            else:
                self.misses.append(guess_letter)
                tries_remains -= 1  # Decrease the number of tries if the guess was wrong
                if verbose:
                    print("Failed. # of tries remaining: {1}".format(guess_letter, tries_remains))

            if tries_remains == 0:
                if verbose:
                    print("Failed game: {0}. Because of: # of tries exceeded!".format(game_id))
                return False

        return False

# Add the predict_with_probs method to GRUInference for compatibility
def predict_with_probs(self, string, misses):
    """
    Predict next letter with probabilities (for compatibility with hangman_local.ipynb)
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

    # Sort predictions
    sorted_predictions = np.argsort(output)[::-1]
    best_chars = [self.id_to_char[x] for x in sorted_predictions]
    
    return best_chars, probs

# Monkey patch the method
GRUInference.predict_with_probs = predict_with_probs

# Example usage
if __name__ == '__main__':
    print("🚀 GRU + Interval-1 Hangman Local Integration")
    print("=" * 50)
    
    # Initialize hangman solver
    game = HangmanLocal()
    
    # Test on a sample word
    test_word = "apple"
    print(f"\n🧪 Testing word: '{test_word}'")
    success = game.start_game(test_word, verbose=True)
    print(f"Result: {'✅ Won' if success else '❌ Lost'}")
    
    # Load test words for evaluation
    test_words_file = "data/dataset/words_not_contained.txt"
    if not os.path.exists(test_words_file):
        test_words_file = "dataset/words_not_contained.txt"
    
    if os.path.exists(test_words_file):
        print(f"\n📚 Loading test words from: {test_words_file}")
        with open(test_words_file, "r") as f:
            test_words = f.read().splitlines()
        
        # Filter words with length > 5
        test_words = [word for word in test_words if len(word) > 5]
        print(f"📝 Loaded {len(test_words)} test words (length > 5)")
        
        # Quick evaluation
        print(f"\n📊 Quick evaluation on 100 words...")
        wins = 0
        for i, word in enumerate(test_words[:100]):
            if game.start_game(word, verbose=False):
                wins += 1
        
        success_rate = wins / 100
        print(f"Success rate: {success_rate:.3f} ({success_rate*100:.1f}%)")
    else:
        print(f"❌ Test words file not found: {test_words_file}")
