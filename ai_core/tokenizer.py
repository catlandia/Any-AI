"""
Tokenizer - Converts text to tokens and back
Built from scratch
"""

import re
import json
from collections import Counter
from typing import List, Dict


class Tokenizer:
    """
    Custom tokenizer for text processing.
    Builds vocabulary from training data.
    """

    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.word_counts = Counter()

        # Special tokens
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"  # Beginning of sequence
        self.eos_token = "<EOS>"  # End of sequence

        self.special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]

        # Initialize special tokens
        for idx, token in enumerate(self.special_tokens):
            self.word_to_idx[token] = idx
            self.idx_to_word[idx] = token

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.

        Args:
            text: Input text string

        Returns:
            List of tokens
        """
        # Simple word tokenization
        # You can enhance this with more sophisticated methods
        text = text.lower()
        # Keep letters, numbers, and some punctuation
        tokens = re.findall(r'\b\w+\b|[.,!?;:]', text)
        return tokens

    def build_vocab(self, texts: List[str]):
        """
        Build vocabulary from a list of texts.

        Args:
            texts: List of text strings
        """
        print("Building vocabulary...")

        # Count all words
        for text in texts:
            tokens = self.tokenize(text)
            self.word_counts.update(tokens)

        # Get most common words
        most_common = self.word_counts.most_common(self.vocab_size - len(self.special_tokens))

        # Add to vocabulary
        for idx, (word, count) in enumerate(most_common, start=len(self.special_tokens)):
            self.word_to_idx[word] = idx
            self.idx_to_word[idx] = word

        print(f"✓ Vocabulary built: {len(self.word_to_idx)} tokens")

    def encode(self, text: str, add_special_tokens=True) -> List[int]:
        """
        Convert text to token indices.

        Args:
            text: Input text
            add_special_tokens: Whether to add BOS/EOS tokens

        Returns:
            List of token indices
        """
        tokens = self.tokenize(text)

        indices = []
        if add_special_tokens:
            indices.append(self.word_to_idx[self.bos_token])

        for token in tokens:
            indices.append(self.word_to_idx.get(token, self.word_to_idx[self.unk_token]))

        if add_special_tokens:
            indices.append(self.word_to_idx[self.eos_token])

        return indices

    def decode(self, indices: List[int], skip_special_tokens=True) -> str:
        """
        Convert token indices back to text.

        Args:
            indices: List of token indices
            skip_special_tokens: Whether to skip special tokens

        Returns:
            Decoded text string
        """
        words = []
        for idx in indices:
            word = self.idx_to_word.get(idx, self.unk_token)
            if skip_special_tokens and word in self.special_tokens:
                continue
            words.append(word)

        # Join words and fix punctuation spacing
        text = " ".join(words)
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        return text

    def save(self, filepath: str):
        """Save tokenizer to file."""
        data = {
            'vocab_size': self.vocab_size,
            'word_to_idx': self.word_to_idx,
            'idx_to_word': {int(k): v for k, v in self.idx_to_word.items()},
            'word_counts': dict(self.word_counts),
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"✓ Tokenizer saved to {filepath}")

    def load(self, filepath: str):
        """Load tokenizer from file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.vocab_size = data['vocab_size']
        self.word_to_idx = data['word_to_idx']
        self.idx_to_word = {int(k): v for k, v in data['idx_to_word'].items()}
        self.word_counts = Counter(data['word_counts'])
        print(f"✓ Tokenizer loaded from {filepath}")

    def get_vocab_size(self) -> int:
        """Get the size of the vocabulary."""
        return len(self.word_to_idx)

    def __len__(self):
        """Return vocabulary size."""
        return len(self.word_to_idx)
