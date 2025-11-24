"""
Dataset Management - Load and prepare training data
"""

import os
import glob


class DatasetManager:
    """Manages training datasets."""

    def __init__(self, data_dir='data/datasets'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def load_text_file(self, filepath):
        """Load a single text file."""
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()

    def load_dataset(self, name=None):
        """
        Load dataset from directory.

        Args:
            name: Specific dataset name (folder) or None for all

        Returns:
            List of text strings
        """
        texts = []

        if name:
            # Load specific dataset
            dataset_path = os.path.join(self.data_dir, name)
            if not os.path.exists(dataset_path):
                raise ValueError(f"Dataset '{name}' not found at {dataset_path}")

            pattern = os.path.join(dataset_path, '**', '*.txt')
            files = glob.glob(pattern, recursive=True)
        else:
            # Load all datasets
            pattern = os.path.join(self.data_dir, '**', '*.txt')
            files = glob.glob(pattern, recursive=True)

        if not files:
            raise ValueError(f"No .txt files found in {self.data_dir}")

        print(f"Loading {len(files)} files...")

        for filepath in files:
            try:
                text = self.load_text_file(filepath)
                # Split into chunks (paragraphs or sentences)
                chunks = self.split_text(text)
                texts.extend(chunks)
            except Exception as e:
                print(f"Warning: Failed to load {filepath}: {e}")

        print(f"✓ Loaded {len(texts)} text examples")
        return texts

    def split_text(self, text, method='paragraph'):
        """
        Split text into chunks.

        Args:
            text: Input text
            method: 'paragraph', 'sentence', or 'fixed'

        Returns:
            List of text chunks
        """
        if method == 'paragraph':
            # Split by double newlines
            chunks = [chunk.strip() for chunk in text.split('\n\n')]
            chunks = [chunk for chunk in chunks if len(chunk) > 20]  # Filter short chunks
        elif method == 'sentence':
            # Simple sentence split
            import re
            chunks = re.split(r'[.!?]+', text)
            chunks = [chunk.strip() for chunk in chunks if len(chunk) > 10]
        elif method == 'fixed':
            # Fixed size chunks
            chunk_size = 500
            chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
        else:
            chunks = [text]

        return chunks

    def prepare_sample_data(self):
        """Create sample training data if no data exists."""
        sample_dir = os.path.join(self.data_dir, 'sample')
        os.makedirs(sample_dir, exist_ok=True)

        sample_file = os.path.join(sample_dir, 'sample.txt')

        if not os.path.exists(sample_file):
            sample_text = """Hello! This is sample training data for your AI.

The model will learn patterns from the text you provide. You can replace this with your own data.

To train your AI, place your text files (.txt) in the data/datasets/ directory. The AI will learn from all .txt files it finds there.

The more diverse and high-quality your training data, the better the AI will perform. You can add:
- Stories and creative writing
- Technical documentation
- Conversational data
- Any text you want the AI to learn from

Training the model on your own data gives you complete control over what it learns. There are no filters or restrictions - the AI learns exactly what you teach it.

Remember: The quality of the AI's output depends on the quality of the training data you provide. Good data makes good AI!

You can organize your data into subdirectories for different topics:
- data/datasets/stories/
- data/datasets/tech/
- data/datasets/conversations/

Happy training!"""

            with open(sample_file, 'w', encoding='utf-8') as f:
                f.write(sample_text)

            print(f"✓ Created sample data at {sample_file}")

        return sample_dir

    def get_dataset_info(self):
        """Get information about available datasets."""
        pattern = os.path.join(self.data_dir, '**', '*.txt')
        files = glob.glob(pattern, recursive=True)

        # Group by subdirectory
        datasets = {}
        for filepath in files:
            rel_path = os.path.relpath(filepath, self.data_dir)
            dataset_name = os.path.dirname(rel_path) or 'root'

            if dataset_name not in datasets:
                datasets[dataset_name] = []
            datasets[dataset_name].append(os.path.basename(filepath))

        return datasets

    def list_datasets(self):
        """Print available datasets."""
        datasets = self.get_dataset_info()

        if not datasets:
            print("No datasets found")
            print(f"Place .txt files in: {self.data_dir}")
            return

        print("\nAvailable datasets:")
        print("-" * 60)
        for dataset_name, files in datasets.items():
            print(f"\n{dataset_name}/")
            for filename in files:
                print(f"  - {filename}")
        print("-" * 60)
