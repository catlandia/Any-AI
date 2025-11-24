"""
Model Manager - Save and load trained models
"""

import torch
import os
import json
from .model import TransformerLanguageModel
from .tokenizer import Tokenizer


class ModelManager:
    """Manages model saving, loading, and persistence."""

    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.checkpoints_dir = os.path.join(models_dir, 'checkpoints')
        os.makedirs(self.checkpoints_dir, exist_ok=True)

    def save_model(self, model, tokenizer, name='my_model', metadata=None):
        """
        Save a complete model with tokenizer.

        Args:
            model: The neural network model
            tokenizer: The tokenizer
            name: Model name
            metadata: Optional metadata dictionary
        """
        model_dir = os.path.join(self.models_dir, name)
        os.makedirs(model_dir, exist_ok=True)

        # Save model state
        model_path = os.path.join(model_dir, 'model.pt')
        torch.save(model.state_dict(), model_path)

        # Save tokenizer
        tokenizer_path = os.path.join(model_dir, 'tokenizer.json')
        tokenizer.save(tokenizer_path)

        # Save model config
        config = {
            'model_info': model.get_model_info(),
            'vocab_size': tokenizer.get_vocab_size(),
            'metadata': metadata or {},
        }
        config_path = os.path.join(model_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        print(f"\n✓ Model saved to {model_dir}")
        print(f"  - model.pt (neural network weights)")
        print(f"  - tokenizer.json (vocabulary)")
        print(f"  - config.json (configuration)")

    def load_model(self, name='my_model', device=None):
        """
        Load a complete model with tokenizer.

        Args:
            name: Model name
            device: Device to load model to

        Returns:
            Tuple of (model, tokenizer, config)
        """
        model_dir = os.path.join(self.models_dir, name)

        if not os.path.exists(model_dir):
            raise ValueError(f"Model '{name}' not found at {model_dir}")

        # Load config
        config_path = os.path.join(model_dir, 'config.json')
        with open(config_path, 'r') as f:
            config = json.load(f)

        # Load tokenizer
        tokenizer = Tokenizer()
        tokenizer_path = os.path.join(model_dir, 'tokenizer.json')
        tokenizer.load(tokenizer_path)

        # Create model
        model_info = config['model_info']
        model = TransformerLanguageModel(
            vocab_size=model_info['vocab_size'],
            embed_dim=model_info['embed_dim'],
            num_layers=model_info['num_layers'],
            max_seq_length=model_info['max_seq_length'],
        )

        # Load model state
        model_path = os.path.join(model_dir, 'model.pt')
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)

        print(f"\n✓ Model loaded from {model_dir}")
        print(f"  Parameters: {model.count_parameters():,}")
        print(f"  Vocabulary: {tokenizer.get_vocab_size()} tokens")

        return model, tokenizer, config

    def list_models(self):
        """List all saved models."""
        if not os.path.exists(self.models_dir):
            return []

        models = []
        for item in os.listdir(self.models_dir):
            item_path = os.path.join(self.models_dir, item)
            if os.path.isdir(item_path) and item != 'checkpoints':
                # Check if it has required files
                model_file = os.path.join(item_path, 'model.pt')
                if os.path.exists(model_file):
                    models.append(item)

        return models

    def print_models(self):
        """Print available models."""
        models = self.list_models()

        if not models:
            print("No saved models found")
            print(f"Models will be saved to: {self.models_dir}")
            return

        print("\nSaved Models:")
        print("-" * 60)
        for model_name in models:
            model_dir = os.path.join(self.models_dir, model_name)
            config_path = os.path.join(model_dir, 'config.json')

            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = json.load(f)
                    params = config['model_info']['total_parameters']
                    print(f"  {model_name} ({params:,} parameters)")
            else:
                print(f"  {model_name}")
        print("-" * 60)

    def delete_model(self, name):
        """Delete a saved model."""
        model_dir = os.path.join(self.models_dir, name)

        if not os.path.exists(model_dir):
            raise ValueError(f"Model '{name}' not found")

        import shutil
        shutil.rmtree(model_dir)
        print(f"✓ Model '{name}' deleted")
