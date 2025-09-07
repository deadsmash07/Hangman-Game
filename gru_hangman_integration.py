#!/usr/bin/env python3
"""
Integration example for GRU + Interval-1 with TrexQuant Hangman API
This shows how to use the trained GRU model with the hangman API
"""

import os
import collections
from gru_interval1_inference import create_gru_predictor

class GRUHangmanAPI:
    """Hangman API with GRU + Interval-1 prediction"""
    
    def __init__(self, model_path, access_token=None, session=None, timeout=None):
        self.guessed_letters = []
        self.misses = []
        
        # Load trained GRU model
        self.predictor = create_gru_predictor(model_path)
        
        # Load dictionary for fallback
        full_dictionary_location = "/workspace/data/dataset/words_250000_train.txt"
        self.full_dictionary = self.build_dictionary(full_dictionary_location)        
        self.full_dictionary_common_letter_sorted = collections.Counter("".join(self.full_dictionary)).most_common()
        self.current_dictionary = []

    def build_dictionary(self, dictionary_file_location):
        """Load dictionary from file"""
        text_file = open(dictionary_file_location, "r")
        full_dictionary = text_file.read().splitlines()
        text_file.close()
        return full_dictionary

    def guess(self, word):
        """
        Main guess function using GRU + Interval-1 approach
        
        Args:
            word: Current word state like "_ p p _ e "
        
        Returns:
            letter: Next letter to guess
        """
        # Clean the word: "_ p p _ e " -> "a..le"
        clean_word = word[::2].replace("_", ".")
        len_word = len(clean_word)
        len_right_letters = len(clean_word) - clean_word.count('.')
    
        # First guess: use predefined order for common word lengths
        if len_right_letters == 0 and len_word in [3, 4, 5, 6, 7, 8, 9, 10]:
            first_guess_order = {
                3: ['a', 'e', 'i', 'o', 'u'],
                4: ['a', 'e', 'i', 'o', 'u'],
                5: ['e', 'a', 'i', 'o', 'u'],
                6: ['e', 'a', 'i', 'o', 'u'],
                7: ['e', 'a', 'i', 'o', 'u'],
                8: ['e', 'a', 'i', 'o', 'u'],
                9: ['e', 'a', 'i', 'o', 'u'],
                10: ['e', 'a', 'i', 'o', 'u']
            }
            
            for letter in first_guess_order.get(len_word, ['e', 'a', 'i', 'o', 'u']):
                if letter not in self.guessed_letters:
                    return letter
        
        # Use GRU model for subsequent guesses
        try:
            predicted_letter = self.predictor.predict(clean_word, self.misses)
            return predicted_letter
        except Exception as e:
            print(f"GRU prediction failed: {e}")
            # Fallback to dictionary frequency
            return self._fallback_guess(clean_word)

    def _fallback_guess(self, clean_word):
        """Fallback to dictionary-based guessing"""
        # Filter dictionary by length and pattern
        possible_words = []
        for word in self.full_dictionary:
            if len(word) == len(clean_word):
                # Check if word matches pattern
                match = True
                for i, char in enumerate(clean_word):
                    if char != '.' and char != word[i]:
                        match = False
                        break
                if match:
                    # Check if word contains any missed letters
                    contains_miss = any(letter in word for letter in self.misses)
                    if not contains_miss:
                        possible_words.append(word)
        
        if possible_words:
            # Count letter frequencies in possible words
            letter_counts = collections.Counter()
            for word in possible_words:
                for char in word:
                    if char not in self.guessed_letters:
                        letter_counts[char] += 1
            
            if letter_counts:
                return letter_counts.most_common(1)[0][0]
        
        # Final fallback: use overall dictionary frequency
        for letter, _ in self.full_dictionary_common_letter_sorted:
            if letter not in self.guessed_letters:
                return letter
        
        return 'a'  # Ultimate fallback

    def start_game(self, word_to_guess, practice=True, verbose=True):
        """Simulate a hangman game for testing"""
        # Reset state
        self.guessed_letters = []
        self.misses = []
        self.current_dictionary = self.full_dictionary

        game_id = 1
        word = "_ " * len(word_to_guess)
        letter_remains = len(word_to_guess)
        tries_remains = 6
        
        if verbose:
            print(f"Starting game! Word: {word}")

        while tries_remains > 0:
            # Get prediction from GRU model
            guess_letter = self.guess(word)
            self.guessed_letters.append(guess_letter)
            
            if verbose:
                print(f"Guessing letter: {guess_letter}")

            if guess_letter in word_to_guess:
                # Correct guess
                for i in range(len(word_to_guess)):
                    if word_to_guess[i] == guess_letter:
                        letter_remains -= 1
                        word = word[:2 * i] + guess_letter + word[2 * i + 1:]
                
                if verbose:
                    print(f"Correct! Word: {word}")
                
                if letter_remains == 0:
                    if verbose:
                        print(f"Success! Word was: {word_to_guess}")
                    return True
            else:
                # Wrong guess
                self.misses.append(guess_letter)
                tries_remains -= 1
                if verbose:
                    print(f"Wrong! Tries remaining: {tries_remains}")

            if tries_remains == 0:
                if verbose:
                    print(f"Failed! Word was: {word_to_guess}")
                return False

        return False

def test_gru_model():
    """Test the GRU model with sample words"""
    model_path = "/workspace/checkpoints/GRU_4_1024_26/best_GRU_4_1024_26.pth"
    
    if not os.path.exists(model_path):
        print("Model not found. Please train the model first:")
        print("python gru_interval1_training.py")
        return
    
    # Create API instance
    api = GRUHangmanAPI(model_path)
    
    # Test words
    test_words = ["apple", "python", "hangman", "machine", "learning"]
    
    print("Testing GRU + Interval-1 Hangman Solver")
    print("=" * 50)
    
    wins = 0
    for word in test_words:
        print(f"\nTesting word: {word}")
        success = api.start_game(word, verbose=True)
        if success:
            wins += 1
        print("-" * 30)
    
    print(f"\nResults: {wins}/{len(test_words)} words solved")
    print(f"Success rate: {wins/len(test_words)*100:.1f}%")

if __name__ == '__main__':
    test_gru_model()
