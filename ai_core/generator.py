"""
Text Generator - Generates text using the trained model
Implements sampling strategies (temperature, top-k, top-p)
"""

import torch
import torch.nn.functional as F


class TextGenerator:
    """
    Text generation engine with various sampling strategies.

    No filtering - generates whatever the model learned.
    """

    def __init__(self, model, tokenizer, device=None):
        self.model = model
        self.tokenizer = tokenizer

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        prompt="",
        max_length=200,
        temperature=0.8,
        top_k=50,
        top_p=0.9,
        num_return_sequences=1
    ):
        """
        Generate text from a prompt.

        Args:
            prompt: Starting text (can be empty)
            max_length: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Keep only top k tokens with highest probability
            top_p: Nucleus sampling threshold
            num_return_sequences: Number of sequences to generate

        Returns:
            List of generated text strings
        """
        generated_texts = []

        for _ in range(num_return_sequences):
            # Encode prompt
            if prompt:
                tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
            else:
                # Start with BOS token
                tokens = [self.tokenizer.word_to_idx[self.tokenizer.bos_token]]

            tokens = torch.tensor([tokens], dtype=torch.long).to(self.device)

            # Generate tokens
            with torch.no_grad():
                for _ in range(max_length):
                    # Get model predictions
                    logits = self.model(tokens)

                    # Get logits for last token
                    next_token_logits = logits[0, -1, :]

                    # Apply temperature
                    next_token_logits = next_token_logits / temperature

                    # Apply top-k filtering
                    if top_k > 0:
                        indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                        next_token_logits[indices_to_remove] = float('-inf')

                    # Apply top-p (nucleus) filtering
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                        # Remove tokens with cumulative probability above the threshold
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0

                        indices_to_remove = sorted_indices[sorted_indices_to_remove]
                        next_token_logits[indices_to_remove] = float('-inf')

                    # Sample from the filtered distribution
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                    # Stop if EOS token is generated
                    if next_token.item() == self.tokenizer.word_to_idx[self.tokenizer.eos_token]:
                        break

                    # Append token to sequence
                    tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)

                    # Truncate if too long (for memory)
                    if tokens.size(1) > self.model.max_seq_length:
                        tokens = tokens[:, -self.model.max_seq_length:]

            # Decode generated tokens
            generated_tokens = tokens[0].cpu().tolist()
            generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            generated_texts.append(generated_text)

        return generated_texts

    def generate_stream(
        self,
        prompt="",
        max_length=200,
        temperature=0.8,
        top_k=50,
        top_p=0.9
    ):
        """
        Generate text token by token (streaming).

        Yields:
            Generated tokens one at a time
        """
        # Encode prompt
        if prompt:
            tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
        else:
            tokens = [self.tokenizer.word_to_idx[self.tokenizer.bos_token]]

        tokens = torch.tensor([tokens], dtype=torch.long).to(self.device)

        # Yield prompt first
        if prompt:
            yield prompt

        # Generate tokens
        with torch.no_grad():
            for _ in range(max_length):
                # Get model predictions
                logits = self.model(tokens)
                next_token_logits = logits[0, -1, :]

                # Apply temperature
                next_token_logits = next_token_logits / temperature

                # Apply top-k filtering
                if top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')

                # Apply top-p filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_token_logits[indices_to_remove] = float('-inf')

                # Sample
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                # Stop if EOS token
                if next_token.item() == self.tokenizer.word_to_idx[self.tokenizer.eos_token]:
                    break

                # Decode and yield the new token
                word = self.tokenizer.idx_to_word.get(next_token.item(), self.tokenizer.unk_token)
                if word not in self.tokenizer.special_tokens:
                    yield " " + word

                # Append token
                tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=1)

                # Truncate if too long
                if tokens.size(1) > self.model.max_seq_length:
                    tokens = tokens[:, -self.model.max_seq_length:]

    def interactive_generation(self):
        """Interactive text generation mode."""
        print("\n" + "="*60)
        print("Interactive Generation Mode")
        print("="*60)
        print("Enter a prompt and watch the AI generate text!")
        print("Type 'quit' to exit")
        print()

        while True:
            try:
                prompt = input("\nPrompt: ").strip()

                if prompt.lower() in ['quit', 'exit', 'q']:
                    break

                if not prompt:
                    print("Please enter a prompt")
                    continue

                print("\nGenerating...\n")
                print("-" * 60)

                # Stream generation
                for token in self.generate_stream(prompt, max_length=150):
                    print(token, end='', flush=True)

                print("\n" + "-" * 60)

            except KeyboardInterrupt:
                print("\n\nGeneration interrupted")
                break
            except Exception as e:
                print(f"\nError: {e}")

        print("\nExiting interactive mode")
