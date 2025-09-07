#!/usr/bin/env python3
"""
Local Evaluation Script for GRU + Interval-1 Hangman Solver
Tests the model on local word lists without API calls

This script evaluates the hybrid approach:
1. GRU model (69.36% accuracy)
2. N-gram probabilities
3. Dictionary frequency analysis
4. Letter order heuristics
"""

import os
import collections
import random
import numpy as np
import re
from tqdm import tqdm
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

class HangmanLocal:
    """Local hangman game simulator with hybrid strategy"""
    
    def __init__(self, model_path=None):
        self.guessed_letters = []
        self.misses = []
        
        # Load dictionary
        full_dictionary_location = "data/dataset/words_250000_train.txt"
        if not os.path.exists(full_dictionary_location):
            # Try alternative path
            full_dictionary_location = "dataset/words_250000_train.txt"
        
        self.full_dictionary = self.build_dictionary(full_dictionary_location)        
        self.full_dictionary_common_letter_sorted = collections.Counter("".join(self.full_dictionary)).most_common()
        
        # Build n-gram model
        print("Building n-gram model...")
        self.n_grams = build_n_gram(self.full_dictionary, max_n=5)
        print("N-gram model built successfully!")
        
        # Load trained GRU model
        if model_path is None:
            # Try to find the model
            possible_paths = [
                "best_GRU_4_1024.pth",
                "checkpoints/GRU_4_1024_26/best_GRU_4_1024_26.pth",
                "/workspace/checkpoints/GRU_4_1024_26/best_GRU_4_1024_26.pth"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
        
        if model_path and os.path.exists(model_path):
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
                gru_prediction = self.gru_predictor.predict(clean_word, self.misses)
                # Convert GRU prediction to probability vector
                gru_probs = np.zeros(26)
                if gru_prediction in self.guessed_letters or gru_prediction in clean_word:
                    # If GRU prediction is invalid, use n-gram
                    gru_probs = ngram_probs
                else:
                    gru_probs[ord(gru_prediction) - 97] = 1.0
            except Exception as e:
                print(f"GRU prediction failed: {e}")
                gru_probs = ngram_probs
        else:
            gru_probs = ngram_probs
        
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
        
        # Combine strategies with weights
        if self.use_gru:
            # GRU + N-gram + Dictionary
            final_probs = (
                0.5 * gru_probs +      # GRU model (50%)
                0.3 * ngram_probs +    # N-gram (30%)
                0.2 * dict_probs       # Dictionary (20%)
            )
        else:
            # N-gram + Dictionary only
            final_probs = (
                0.7 * ngram_probs +    # N-gram (70%)
                0.3 * dict_probs       # Dictionary (30%)
            )
        
        # Normalize probabilities
        if np.sum(final_probs) > 0:
            final_probs = final_probs / np.sum(final_probs)
        else:
            # Ultimate fallback
            for i in range(26):
                char = chr(97 + i)
                if char not in self.guessed_letters and char not in clean_word:
                    final_probs[i] = 1.0
                    break
        
        # Return letter with highest probability
        best_letter_idx = np.argmax(final_probs)
        return chr(97 + best_letter_idx)
    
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

def evaluate_on_test_words(game, test_words, num_tests=1000, verbose=False):
    """Evaluate the hangman solver on test words"""
    print(f"🎯 Evaluating on {num_tests} test words...")
    
    # Shuffle test words
    random.shuffle(test_words)
    test_words = test_words[:num_tests]
    
    wins = 0
    total_guesses = 0
    
    for i, word in enumerate(tqdm(test_words, desc="Playing games")):
        if game.start_game(word, verbose=verbose):
            wins += 1
        total_guesses += len(game.guessed_letters)
    
    success_rate = wins / len(test_words)
    avg_guesses = total_guesses / len(test_words)
    
    print(f"\n📊 Results:")
    print(f"Games played: {len(test_words)}")
    print(f"Games won: {wins}")
    print(f"Success rate: {success_rate:.3f} ({success_rate*100:.1f}%)")
    print(f"Average guesses per game: {avg_guesses:.2f}")
    
    return success_rate, avg_guesses

def main():
    """Main evaluation function"""
    print("🚀 GRU + Interval-1 Local Hangman Evaluation")
    print("=" * 50)
    
    # Initialize hangman solver
    game = HangmanLocal()
    
    # Load test words
    test_words_file = "data/dataset/words_not_contained.txt"
    if not os.path.exists(test_words_file):
        test_words_file = "dataset/words_not_contained.txt"
    
    if not os.path.exists(test_words_file):
        print(f"❌ Test words file not found: {test_words_file}")
        return
    
    print(f"📚 Loading test words from: {test_words_file}")
    with open(test_words_file, "r") as f:
        test_words = f.read().splitlines()
    
    # Filter words with length > 5 for better evaluation
    test_words = [word for word in test_words if len(word) > 5]
    print(f"📝 Loaded {len(test_words)} test words (length > 5)")
    
    # Test on a sample first
    print("\n🧪 Testing on sample words...")
    sample_words = test_words[:5]
    for word in sample_words:
        print(f"\nTesting word: '{word}'")
        success = game.start_game(word, verbose=True)
        print(f"Result: {'✅ Won' if success else '❌ Lost'}")
    
    # Full evaluation
    print(f"\n📊 Running full evaluation...")
    success_rate, avg_guesses = evaluate_on_test_words(game, test_words, num_tests=1000, verbose=False)
    
    # Multiple runs for stability
    print(f"\n🔄 Running multiple evaluations for stability...")
    final_rates = []
    for run in range(5):
        print(f"\nRun {run + 1}/5:")
        rate, _ = evaluate_on_test_words(game, test_words, num_tests=200, verbose=False)
        final_rates.append(rate)
    
    avg_rate = sum(final_rates) / len(final_rates)
    print(f"\n🏆 Final Results:")
    print(f"Average success rate over 5 runs: {avg_rate:.3f} ({avg_rate*100:.1f}%)")
    print(f"Individual run rates: {[f'{r:.3f}' for r in final_rates]}")

if __name__ == '__main__':
    main()
