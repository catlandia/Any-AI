#!/usr/bin/env python3
"""
Any-AI Menu System
Easy-to-use interface for training and using your AI
"""

import os
import sys
import configparser

try:
    from colorama import init, Fore, Style
    init()
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False

import torch
from ai_core import TransformerLanguageModel, Tokenizer, Trainer, TextGenerator
from ai_core.dataset import DatasetManager
from ai_core.model_manager import ModelManager


class Menu:
    """Main menu system for Any-AI."""

    def __init__(self):
        self.config = self.load_config()
        self.dataset_manager = DatasetManager()
        self.model_manager = ModelManager()
        self.current_model = None
        self.current_tokenizer = None
        self.current_generator = None

    def load_config(self):
        """Load configuration from file."""
        config = configparser.ConfigParser()
        if os.path.exists('config.ini'):
            config.read('config.ini')
        return config

    def print_header(self):
        """Print the application header."""
        if HAS_COLOR:
            print(Fore.CYAN + "\n" + "="*70)
            print(f"{' '*20}🧠 ANY-AI - Real Neural Network{' '*20}")
            print("="*70 + Style.RESET_ALL)
        else:
            print("\n" + "="*70)
            print(f"{' '*20}ANY-AI - Real Neural Network{' '*20}")
            print("="*70)

    def print_menu(self):
        """Print the main menu."""
        if HAS_COLOR:
            print(Fore.YELLOW + "\nMain Menu:" + Style.RESET_ALL)
        else:
            print("\nMain Menu:")

        print("\n[1] Train New Model")
        print("[2] Load Existing Model")
        print("[3] Generate Text (Interactive)")
        print("[4] Generate Text (Single Prompt)")
        print("[5] Manage Datasets")
        print("[6] Manage Models")
        print("[7] Model Information")
        print("[8] Settings")
        print("[9] Exit")
        print()

    def train_model(self):
        """Train a new model."""
        if HAS_COLOR:
            print(Fore.GREEN + "\n=== Train New Model ===" + Style.RESET_ALL)
        else:
            print("\n=== Train New Model ===")

        # Check for data
        try:
            self.dataset_manager.list_datasets()
            texts = self.dataset_manager.load_dataset()
        except ValueError as e:
            print(f"\n{e}")
            print("\nCreating sample data...")
            self.dataset_manager.prepare_sample_data()
            texts = self.dataset_manager.load_dataset()

        if len(texts) < 10:
            print("\nWarning: Very small dataset. For best results, add more training data.")
            print(f"Current examples: {len(texts)}")
            if input("\nContinue anyway? (y/n): ").lower() != 'y':
                return

        # Get training parameters
        print("\nTraining Configuration:")
        vocab_size = int(self.config.get('model', 'vocab_size', fallback='10000'))
        embed_dim = int(self.config.get('model', 'embed_dim', fallback='256'))
        num_layers = int(self.config.get('model', 'num_layers', fallback='6'))
        epochs = int(self.config.get('training', 'epochs', fallback='10'))
        batch_size = int(self.config.get('training', 'batch_size', fallback='32'))

        print(f"  Vocabulary Size: {vocab_size}")
        print(f"  Embedding Dimension: {embed_dim}")
        print(f"  Number of Layers: {num_layers}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch Size: {batch_size}")

        if input("\nUse these settings? (y/n): ").lower() != 'y':
            print("Edit config.ini to change settings")
            return

        # Create tokenizer
        print("\nInitializing tokenizer...")
        tokenizer = Tokenizer(vocab_size=vocab_size)
        tokenizer.build_vocab(texts)

        # Create model
        print("\nCreating neural network...")
        model = TransformerLanguageModel(
            vocab_size=len(tokenizer),
            embed_dim=embed_dim,
            num_heads=int(self.config.get('model', 'num_heads', fallback='8')),
            num_layers=num_layers,
            max_seq_length=int(self.config.get('model', 'max_seq_length', fallback='512')),
            dropout=float(self.config.get('model', 'dropout', fallback='0.1'))
        )

        print(f"✓ Model created with {model.count_parameters():,} parameters")

        # Create trainer
        trainer = Trainer(
            model,
            tokenizer,
            learning_rate=float(self.config.get('training', 'learning_rate', fallback='0.0001'))
        )

        # Train
        input("\nPress Enter to start training...")
        trainer.train(
            texts=texts,
            epochs=epochs,
            batch_size=batch_size
        )

        # Save model
        print("\nTraining complete!")
        model_name = input("\nEnter a name for this model (default: my_model): ").strip()
        if not model_name:
            model_name = "my_model"

        self.model_manager.save_model(model, tokenizer, name=model_name)

        # Load the trained model
        self.current_model = model
        self.current_tokenizer = tokenizer
        self.current_generator = TextGenerator(model, tokenizer)

        if HAS_COLOR:
            print(Fore.GREEN + "\n✓ Model trained and ready to use!" + Style.RESET_ALL)
        else:
            print("\n✓ Model trained and ready to use!")

    def load_model(self):
        """Load an existing model."""
        if HAS_COLOR:
            print(Fore.GREEN + "\n=== Load Model ===" + Style.RESET_ALL)
        else:
            print("\n=== Load Model ===")

        self.model_manager.print_models()
        models = self.model_manager.list_models()

        if not models:
            print("\nNo models available. Train a model first.")
            return

        model_name = input("\nEnter model name to load: ").strip()

        if not model_name or model_name not in models:
            print("Invalid model name")
            return

        try:
            model, tokenizer, config = self.model_manager.load_model(model_name)
            self.current_model = model
            self.current_tokenizer = tokenizer
            self.current_generator = TextGenerator(model, tokenizer)

            if HAS_COLOR:
                print(Fore.GREEN + "\n✓ Model loaded successfully!" + Style.RESET_ALL)
            else:
                print("\n✓ Model loaded successfully!")

        except Exception as e:
            print(f"\nError loading model: {e}")

    def generate_interactive(self):
        """Interactive text generation."""
        if self.current_generator is None:
            print("\nNo model loaded. Please train or load a model first.")
            return

        self.current_generator.interactive_generation()

    def generate_single(self):
        """Single prompt text generation."""
        if self.current_generator is None:
            print("\nNo model loaded. Please train or load a model first.")
            return

        print("\n=== Generate Text ===")
        prompt = input("\nEnter prompt (or leave empty): ").strip()

        temperature = float(input("Temperature (0.1-2.0, default 0.8): ") or "0.8")
        max_length = int(input("Max length (default 200): ") or "200")

        print("\nGenerating...\n")
        print("-" * 70)

        try:
            texts = self.current_generator.generate(
                prompt=prompt,
                max_length=max_length,
                temperature=temperature
            )

            for text in texts:
                print(text)

            print("-" * 70)

        except Exception as e:
            print(f"\nError: {e}")

    def manage_datasets(self):
        """Manage datasets."""
        if HAS_COLOR:
            print(Fore.CYAN + "\n=== Manage Datasets ===" + Style.RESET_ALL)
        else:
            print("\n=== Manage Datasets ===")

        print("\n[1] List Datasets")
        print("[2] Create Sample Data")
        print("[3] View Dataset Location")
        print("[4] Back")

        choice = input("\nChoice: ").strip()

        if choice == '1':
            self.dataset_manager.list_datasets()
        elif choice == '2':
            self.dataset_manager.prepare_sample_data()
        elif choice == '3':
            print(f"\nDataset directory: {os.path.abspath(self.dataset_manager.data_dir)}")
            print("Place your .txt files here for training")

    def manage_models(self):
        """Manage saved models."""
        if HAS_COLOR:
            print(Fore.CYAN + "\n=== Manage Models ===" + Style.RESET_ALL)
        else:
            print("\n=== Manage Models ===")

        print("\n[1] List Models")
        print("[2] Delete Model")
        print("[3] Back")

        choice = input("\nChoice: ").strip()

        if choice == '1':
            self.model_manager.print_models()
        elif choice == '2':
            self.model_manager.print_models()
            models = self.model_manager.list_models()
            if models:
                model_name = input("\nEnter model name to delete: ").strip()
                if model_name in models:
                    confirm = input(f"Delete '{model_name}'? (yes/no): ").lower()
                    if confirm == 'yes':
                        self.model_manager.delete_model(model_name)

    def show_model_info(self):
        """Show current model information."""
        if self.current_model is None:
            print("\nNo model loaded")
            return

        print("\n=== Model Information ===")
        info = self.current_model.get_model_info()

        print(f"\nVocabulary Size: {info['vocab_size']:,}")
        print(f"Embedding Dimension: {info['embed_dim']}")
        print(f"Number of Layers: {info['num_layers']}")
        print(f"Max Sequence Length: {info['max_seq_length']}")
        print(f"Total Parameters: {info['total_parameters']:,}")

        device = next(self.current_model.parameters()).device
        print(f"Device: {device}")

    def settings(self):
        """Show settings."""
        print("\n=== Settings ===")
        print(f"\nConfiguration file: {os.path.abspath('config.ini')}")
        print("\nEdit config.ini to change training parameters")
        print("\nCurrent settings:")

        if os.path.exists('config.ini'):
            with open('config.ini', 'r') as f:
                print(f.read())

    def run(self):
        """Run the main menu loop."""
        while True:
            try:
                self.print_header()

                # Show current model status
                if self.current_model:
                    if HAS_COLOR:
                        print(Fore.GREEN + f"\nCurrent Model: Loaded ({self.current_model.count_parameters():,} parameters)" + Style.RESET_ALL)
                    else:
                        print(f"\nCurrent Model: Loaded ({self.current_model.count_parameters():,} parameters)")
                else:
                    if HAS_COLOR:
                        print(Fore.YELLOW + "\nCurrent Model: None (train or load a model)" + Style.RESET_ALL)
                    else:
                        print("\nCurrent Model: None (train or load a model)")

                self.print_menu()

                choice = input("Choice: ").strip()

                if choice == '1':
                    self.train_model()
                elif choice == '2':
                    self.load_model()
                elif choice == '3':
                    self.generate_interactive()
                elif choice == '4':
                    self.generate_single()
                elif choice == '5':
                    self.manage_datasets()
                elif choice == '6':
                    self.manage_models()
                elif choice == '7':
                    self.show_model_info()
                elif choice == '8':
                    self.settings()
                elif choice == '9':
                    print("\nGoodbye! 🧠")
                    break
                else:
                    print("\nInvalid choice")

                input("\nPress Enter to continue...")

            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except Exception as e:
                print(f"\nError: {e}")
                import traceback
                traceback.print_exc()
                input("\nPress Enter to continue...")


if __name__ == "__main__":
    menu = Menu()
    menu.run()
