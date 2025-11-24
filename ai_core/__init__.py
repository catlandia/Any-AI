"""
Real AI Core - Neural Network Implementation
Built from scratch with PyTorch
"""

from .model import TransformerLanguageModel
from .tokenizer import Tokenizer
from .trainer import Trainer
from .generator import TextGenerator

__version__ = "2.0.0"
__all__ = ["TransformerLanguageModel", "Tokenizer", "Trainer", "TextGenerator"]
