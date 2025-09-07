#!/usr/bin/env python3
"""
GRU + Interval-1 Hangman Evaluation Script for TrexQuant API
Integrates trained GRU model with N-gram heuristics for optimal performance

This script combines:
1. Trained GRU model (69.36% accuracy)
2. N-gram probabilities 
3. Letter frequency analysis
4. TrexQuant API integration
"""

import json
import requests
import random
import string
import secrets
import time
import re
import collections
import numpy as np
import torch
import torch.nn as nn
import os
import sys

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gru_interval1_inference import GRUInference, INFERENCE_CONFIG

try:
    from urllib.parse import parse_qs, urlencode, urlparse
except ImportError:
    from urlparse import parse_qs, urlparse
    from urllib import urlencode

from requests.packages.urllib3.exceptions import InsecureRequestWarning
requests.packages.urllib3.disable_warnings(InsecureRequestWarning)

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

class HangmanAPI(object):
    def __init__(self, access_token=None, session=None, timeout=None):
        self.hangman_url = self.determine_hangman_url()
        self.access_token = access_token
        self.session = session or requests.Session()
        self.timeout = timeout
        self.guessed_letters = []
        self.misses = []
        
        # Load dictionary
        full_dictionary_location = "data/dataset/words_250000_train.txt"
        self.full_dictionary = self.build_dictionary(full_dictionary_location)        
        self.full_dictionary_common_letter_sorted = collections.Counter("".join(self.full_dictionary)).most_common()
        
        # Build n-gram model
        print("Building n-gram model...")
        self.n_grams = build_n_gram(self.full_dictionary, max_n=5)
        print("N-gram model built successfully!")
        
        # Load trained GRU model
        print("Loading GRU model...")
        model_path = "best_GRU_4_1024.pth"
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
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"GRU model not found. Tried: {model_path}")
        
        self.gru_predictor = GRUInference(model_path, INFERENCE_CONFIG)
        print("GRU model loaded successfully!")
        
        self.current_dictionary = []
        
    @staticmethod
    def determine_hangman_url():
        links = ['https://trexsim.com', 'https://sg.trexsim.com']
        data = {link: 0 for link in links}

        for link in links:
            requests.get(link)
            for i in range(10):
                s = time.time()
                requests.get(link)
                data[link] = time.time() - s

        link = sorted(data.items(), key=lambda x: x[1])[0][0]
        link += '/trexsim/hangman'
        return link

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
        
        # Strategy 4: GRU model prediction
        try:
            gru_prediction = self.gru_predictor.predict(clean_word, self.misses)
            # Convert GRU prediction to probability vector
            gru_probs = np.zeros(26)
            if gru_prediction in self.guessed_letters or gru_prediction in clean_word:
                # If GRU prediction is invalid, use fallback
                gru_probs = ngram_probs
            else:
                gru_probs[ord(gru_prediction) - 97] = 1.0
        except Exception as e:
            print(f"GRU prediction failed: {e}")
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
        
        # Combine all strategies with weights
        # GRU gets highest weight, then n-gram, then dictionary
        final_probs = (
            0.5 * gru_probs +      # GRU model (50%)
            0.3 * ngram_probs +    # N-gram (30%)
            0.2 * dict_probs       # Dictionary (20%)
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
                
    def start_game(self, practice=True, verbose=True):
        """Start a new hangman game"""
        # Reset state
        self.guessed_letters = []
        self.misses = []
        self.current_dictionary = self.full_dictionary
                         
        response = self.request("/new_game", {"practice": practice})
        if response.get('status') == "approved":
            game_id = response.get('game_id')
            word = response.get('word')
            tries_remains = response.get('tries_remains')
            if verbose:
                print("Successfully start a new game! Game ID: {0}. # of tries remaining: {1}. Word: {2}.".format(game_id, tries_remains, word))
            
            while tries_remains > 0:
                # Get guessed letter from our hybrid algorithm
                guess_letter = self.guess(word)
                    
                # Append guessed letter to guessed letters
                self.guessed_letters.append(guess_letter)
                if verbose:
                    print("Guessing letter: {0}".format(guess_letter))
                    
                try:    
                    res = self.request("/guess_letter", {"request": "guess_letter", "game_id": game_id, "letter": guess_letter})
                except HangmanAPIError:
                    print('HangmanAPIError exception caught on request.')
                    continue
                except Exception as e:
                    print('Other exception caught on request.')
                    raise e
               
                if verbose:
                    print("Server response: {0}".format(res))
                status = res.get('status')
                tries_remains = res.get('tries_remains')
                
                if status == "success":
                    if verbose:
                        print("Successfully finished game: {0}".format(game_id))
                    return True
                elif status == "failed":
                    reason = res.get('reason', '# of tries exceeded!')
                    if verbose:
                        print("Failed game: {0}. Because of: {1}".format(game_id, reason))
                    return False
                elif status == "ongoing":
                    word = res.get('word')
                    # Track misses
                    if guess_letter not in word:
                        self.misses.append(guess_letter)
        else:
            if verbose:
                print("Failed to start a new game")
        return status == "success"
        
    def my_status(self):
        """Get current game statistics"""
        return self.request("/my_status", {})
    
    def request(self, path, args=None, post_args=None, method=None):
        """Make API request"""
        if args is None:
            args = dict()
        if post_args is not None:
            method = "POST"

        # Add access_token
        if self.access_token:
            if post_args and "access_token" not in post_args:
                post_args["access_token"] = self.access_token
            elif "access_token" not in args:
                args["access_token"] = self.access_token

        time.sleep(0.2)

        num_retry, time_sleep = 50, 2
        for it in range(num_retry):
            try:
                response = self.session.request(
                    method or "GET",
                    self.hangman_url + path,
                    timeout=self.timeout,
                    params=args,
                    data=post_args,
                    verify=False
                )
                break
            except requests.HTTPError as e:
                response = json.loads(e.read())
                raise HangmanAPIError(response)
            except requests.exceptions.SSLError as e:
                if it + 1 == num_retry:
                    raise
                time.sleep(time_sleep)

        headers = response.headers
        if 'json' in headers['content-type']:
            result = response.json()
        elif "access_token" in parse_qs(response.text):
            query_str = parse_qs(response.text)
            if "access_token" in query_str:
                result = {"access_token": query_str["access_token"][0]}
                if "expires" in query_str:
                    result["expires"] = query_str["expires"][0]
            else:
                raise HangmanAPIError(response.json())
        else:
            raise HangmanAPIError('Maintype was not text, or querystring')

        if result and isinstance(result, dict) and result.get("error"):
            raise HangmanAPIError(result)
        return result
    
class HangmanAPIError(Exception):
    def __init__(self, result):
        self.result = result
        self.code = None
        try:
            self.type = result["error_code"]
        except (KeyError, TypeError):
            self.type = ""

        try:
            self.message = result["error_description"]
        except (KeyError, TypeError):
            try:
                self.message = result["error"]["message"]
                self.code = result["error"].get("code")
                if not self.type:
                    self.type = result["error"].get("type", "")
            except (KeyError, TypeError):
                try:
                    self.message = result["error_msg"]
                except (KeyError, TypeError):
                    self.message = result

        Exception.__init__(self, self.message)

def main():
    """Main evaluation function"""
    print("🚀 GRU + Interval-1 Hangman Evaluation Script")
    print("=" * 50)
    
    # Initialize API (replace with your access token)
    api = HangmanAPI(access_token="c628177117c39902a04d2ce8db6f85", timeout=2000)
    
    print("\n📊 Playing practice games...")
    
    # Play practice games
    for i in range(10):  # Start with 10 practice games
        print(f"\n🎮 Practice Game {i+1}/10")
        success = api.start_game(practice=True, verbose=True)
        if success:
            print("✅ Game won!")
        else:
            print("❌ Game lost!")
        
        # Get current statistics
        [total_practice_runs, total_recorded_runs, total_recorded_successes, total_practice_successes] = api.my_status()
        practice_success_rate = total_practice_successes / total_practice_runs if total_practice_runs > 0 else 0
        print(f"📈 Current practice success rate: {practice_success_rate:.3f}")
        
        time.sleep(1)  # Rate limiting
    
    print(f"\n🏆 Final Practice Results:")
    [total_practice_runs, total_recorded_runs, total_recorded_successes, total_practice_successes] = api.my_status()
    practice_success_rate = total_practice_successes / total_practice_runs if total_practice_runs > 0 else 0
    print(f"Practice games: {total_practice_runs}")
    print(f"Practice wins: {total_practice_successes}")
    print(f"Practice success rate: {practice_success_rate:.3f}")
    
    # Ask user if they want to proceed with recorded games
    print("\n" + "="*50)
    print("⚠️  RECORDED GAMES WARNING")
    print("="*50)
    print("The following will play 1000 RECORDED games.")
    print("This will be your final submission!")
    print("Make sure you're satisfied with the practice results.")
    
    proceed = input("\nDo you want to proceed with recorded games? (yes/no): ").lower().strip()
    
    if proceed == 'yes':
        print("\n🎯 Starting recorded games...")
        for i in range(1000):
            print(f'Playing game {i+1}/1000...')
            api.start_game(practice=False, verbose=False)
            time.sleep(0.5)  # Rate limiting
        
        print("\n🏆 Final Results:")
        [total_practice_runs, total_recorded_runs, total_recorded_successes, total_practice_successes] = api.my_status()
        success_rate = total_recorded_successes / total_recorded_runs if total_recorded_runs > 0 else 0
        print(f"Recorded games: {total_recorded_runs}")
        print(f"Recorded wins: {total_recorded_successes}")
        print(f"Final success rate: {success_rate:.3f}")
    else:
        print("Recorded games cancelled. Practice only.")

if __name__ == '__main__':
    main()
