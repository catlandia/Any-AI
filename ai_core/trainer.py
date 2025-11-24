"""
Training Engine - Trains the neural network
Implements backpropagation and optimization
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import time
import os
from tqdm import tqdm


class TextDataset(Dataset):
    """Dataset for text training."""

    def __init__(self, texts, tokenizer, max_length=512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        tokens = self.tokenizer.encode(text, add_special_tokens=True)

        # Truncate or pad
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        else:
            # Pad with PAD token
            pad_idx = self.tokenizer.word_to_idx[self.tokenizer.pad_token]
            tokens = tokens + [pad_idx] * (self.max_length - len(tokens))

        return torch.tensor(tokens, dtype=torch.long)


class Trainer:
    """
    Neural network trainer with backpropagation.

    Trains the model using gradient descent and backpropagation.
    """

    def __init__(
        self,
        model,
        tokenizer,
        learning_rate=0.0001,
        device=None
    ):
        self.model = model
        self.tokenizer = tokenizer

        # Device selection
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model.to(self.device)

        # Optimizer (Adam with backpropagation)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # Loss function
        self.criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.word_to_idx[tokenizer.pad_token])

        # Training stats
        self.training_stats = {
            'losses': [],
            'epochs_completed': 0,
            'total_steps': 0,
        }

        print(f"✓ Trainer initialized on device: {self.device}")
        print(f"✓ Model parameters: {model.count_parameters():,}")

    def train_epoch(self, dataloader, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = len(dataloader)

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

        for batch_idx, batch in enumerate(progress_bar):
            batch = batch.to(self.device)

            # Input is all tokens except the last
            input_ids = batch[:, :-1]
            # Target is all tokens except the first
            target_ids = batch[:, 1:]

            # Forward pass
            logits = self.model(input_ids)

            # Calculate loss
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                target_ids.reshape(-1)
            )

            # Backward pass (backpropagation)
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Update weights
            self.optimizer.step()

            total_loss += loss.item()
            self.training_stats['total_steps'] += 1

            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
            })

        avg_loss = total_loss / num_batches
        self.training_stats['losses'].append(avg_loss)
        self.training_stats['epochs_completed'] += 1

        return avg_loss

    def train(
        self,
        texts,
        epochs=10,
        batch_size=32,
        max_length=512,
        save_dir='models/checkpoints',
        save_every=1
    ):
        """
        Train the model on text data.

        Args:
            texts: List of text strings
            epochs: Number of training epochs
            batch_size: Batch size
            max_length: Maximum sequence length
            save_dir: Directory to save checkpoints
            save_every: Save checkpoint every N epochs
        """
        print("\n" + "="*60)
        print("Starting Training")
        print("="*60)

        # Create dataset
        dataset = TextDataset(texts, self.tokenizer, max_length)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        print(f"Dataset size: {len(dataset)} examples")
        print(f"Batches per epoch: {len(dataloader)}")
        print(f"Training for {epochs} epochs")
        print()

        # Training loop
        start_time = time.time()

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()

            # Train one epoch
            avg_loss = self.train_epoch(dataloader, epoch)

            epoch_time = time.time() - epoch_start

            print(f"\nEpoch {epoch}/{epochs} completed in {epoch_time:.2f}s")
            print(f"Average Loss: {avg_loss:.4f}")

            # Save checkpoint
            if epoch % save_every == 0:
                self.save_checkpoint(save_dir, epoch)

        total_time = time.time() - start_time
        print("\n" + "="*60)
        print(f"Training completed in {total_time:.2f}s")
        print(f"Final loss: {avg_loss:.4f}")
        print("="*60)

    def save_checkpoint(self, save_dir, epoch):
        """Save model checkpoint."""
        os.makedirs(save_dir, exist_ok=True)

        checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pt')

        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_stats': self.training_stats,
            'model_config': self.model.get_model_info(),
        }, checkpoint_path)

        print(f"✓ Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_stats = checkpoint['training_stats']

        print(f"✓ Checkpoint loaded: {checkpoint_path}")
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Total steps: {self.training_stats['total_steps']}")
