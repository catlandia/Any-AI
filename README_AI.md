# Any-AI: Real Neural Network AI System

## 🧠 What Makes This REAL AI

This is **NOT** just an API wrapper. This is a **real neural network** built from scratch with:

### Architecture
- **Transformer-based Language Model** - The same architecture that powers GPT, built from the ground up
- **Multi-Head Self-Attention** - Real attention mechanisms for understanding context
- **Positional Encoding** - Sinusoidal position embeddings
- **Feed-Forward Networks** - Deep neural processing layers
- **Layer Normalization** - For training stability
- **Dropout Regularization** - Prevents overfitting

### Training
- **Backpropagation** - Real gradient descent optimization
- **Adam Optimizer** - Adaptive learning rate optimization
- **Cross-Entropy Loss** - Standard language modeling loss
- **Gradient Clipping** - Prevents exploding gradients
- **Custom Dataset Loading** - Train on YOUR data
- **Checkpoint System** - Save and resume training

### Text Generation
- **Autoregressive Generation** - Generates text token by token
- **Temperature Sampling** - Control randomness (0.1 = focused, 2.0 = creative)
- **Top-K Sampling** - Keep only top K most likely tokens
- **Nucleus (Top-P) Sampling** - Dynamic probability cutoff
- **Streaming Generation** - See text generate in real-time

### No Filters, No Restrictions
- **No content filtering** - The AI learns exactly what you teach it
- **No API limits** - Run unlimited generations locally
- **No censorship** - Your model, your rules
- **Complete control** - You own the weights and training data

## 📦 Installation

### Automatic Installation (Recommended)

**Linux/Mac:**
```bash
chmod +x install.sh
./install.sh
```

**Windows:**
```cmd
install.bat
```

### Manual Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install PyTorch (CPU version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
pip install numpy tqdm colorama rich

# Create directories
mkdir -p data/datasets models/checkpoints logs
```

## 🚀 Quick Start

1. **Run the installer:**
   ```bash
   ./install.sh  # or install.bat on Windows
   ```

2. **Activate virtual environment:**
   ```bash
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   ```

3. **Start the menu:**
   ```bash
   python menu.py
   ```

4. **Train your first model:**
   - Select option [1] Train New Model
   - The system will create sample data if needed
   - Training will start automatically
   - Save your model when complete

5. **Generate text:**
   - Select option [3] for interactive generation
   - Or option [4] for single prompts

## 📚 Training Your AI

### Prepare Training Data

1. Create text files (.txt) with your training data
2. Place them in `data/datasets/`
3. You can organize into subdirectories:
   ```
   data/datasets/
   ├── stories/
   │   ├── story1.txt
   │   └── story2.txt
   ├── conversations/
   │   └── chat_logs.txt
   └── technical/
       └── documentation.txt
   ```

### Training Process

The training process:
1. **Tokenization** - Converts text to numerical tokens
2. **Vocabulary Building** - Creates a vocabulary from your data
3. **Neural Network Creation** - Initializes the transformer model
4. **Forward Pass** - Data flows through the network
5. **Loss Calculation** - Measures prediction error
6. **Backpropagation** - Calculates gradients
7. **Weight Update** - Adjusts neural network parameters
8. **Repeat** - For multiple epochs until convergence

### Training Tips

**Small Dataset (< 1 MB):**
- Use smaller model: embed_dim=128, num_layers=4
- More epochs: 20-50
- Lower learning rate: 0.00005

**Medium Dataset (1-10 MB):**
- Default settings work well
- 10-20 epochs
- Monitor for overfitting

**Large Dataset (> 10 MB):**
- Larger model: embed_dim=512, num_layers=8
- More vocabulary: vocab_size=20000
- Batch size: 64 or higher

## ⚙️ Configuration

Edit `config.ini` to adjust parameters:

```ini
[model]
embed_dim = 256          # Size of embeddings (128-512)
num_heads = 8            # Number of attention heads
num_layers = 6           # Depth of network (4-12)
vocab_size = 10000       # Size of vocabulary
max_seq_length = 512     # Maximum context length
dropout = 0.1            # Dropout rate (0.0-0.3)

[training]
batch_size = 32          # Batch size (16-64)
learning_rate = 0.0001   # Learning rate (0.00001-0.001)
epochs = 10              # Number of training epochs
save_every = 100         # Save checkpoint every N steps
log_every = 10           # Log progress every N steps

[generation]
temperature = 0.8        # Sampling temperature (0.1-2.0)
top_k = 50              # Top-K sampling
top_p = 0.9             # Nucleus sampling
max_length = 200        # Max tokens to generate
```

## 🎯 Usage Examples

### Interactive Mode

```bash
python menu.py
# Select option [3] - Generate Text (Interactive)
# Enter prompts and see real-time generation
```

### Python API

```python
from ai_core import TransformerLanguageModel, Tokenizer, TextGenerator
from ai_core.model_manager import ModelManager

# Load trained model
manager = ModelManager()
model, tokenizer, config = manager.load_model('my_model')

# Create generator
generator = TextGenerator(model, tokenizer)

# Generate text
texts = generator.generate(
    prompt="Once upon a time",
    max_length=200,
    temperature=0.8
)

print(texts[0])
```

### Training via API

```python
from ai_core import TransformerLanguageModel, Tokenizer, Trainer
from ai_core.dataset import DatasetManager

# Load data
dataset_manager = DatasetManager()
texts = dataset_manager.load_dataset()

# Create tokenizer
tokenizer = Tokenizer(vocab_size=10000)
tokenizer.build_vocab(texts)

# Create model
model = TransformerLanguageModel(
    vocab_size=len(tokenizer),
    embed_dim=256,
    num_heads=8,
    num_layers=6
)

# Train
trainer = Trainer(model, tokenizer, learning_rate=0.0001)
trainer.train(texts, epochs=10, batch_size=32)

# Save
from ai_core.model_manager import ModelManager
manager = ModelManager()
manager.save_model(model, tokenizer, name='my_trained_model')
```

## 🔧 Technical Details

### Model Architecture

```
Input Tokens
    ↓
Token Embedding (vocab_size → embed_dim)
    ↓
Positional Encoding
    ↓
Transformer Block 1
├── Multi-Head Attention
├── Layer Norm
├── Feed Forward
└── Layer Norm
    ↓
Transformer Block 2
    ...
    ↓
Transformer Block N
    ↓
Output Projection (embed_dim → vocab_size)
    ↓
Softmax → Probabilities
```

### Attention Mechanism

```python
Q, K, V = Linear(x)  # Query, Key, Value projections
scores = (Q @ K.T) / sqrt(d_k)  # Attention scores
attn = softmax(scores)  # Attention weights
output = attn @ V  # Weighted values
```

### Training Algorithm

```python
for epoch in range(epochs):
    for batch in dataloader:
        # Forward pass
        logits = model(input_ids)

        # Calculate loss
        loss = cross_entropy(logits, targets)

        # Backward pass (backpropagation)
        loss.backward()

        # Update weights
        optimizer.step()
        optimizer.zero_grad()
```

## 📊 Model Specifications

| Parameter | Small | Medium | Large |
|-----------|-------|--------|-------|
| Embed Dim | 128 | 256 | 512 |
| Layers | 4 | 6 | 12 |
| Heads | 4 | 8 | 16 |
| Parameters | ~5M | ~20M | ~100M |
| Training Time (1MB data) | 5-10 min | 15-30 min | 1-2 hours |

## 🎓 Understanding the AI

### What is a Transformer?

A transformer is a neural network architecture that uses **attention mechanisms** to understand relationships between words. Unlike simple pattern matching, transformers:
- Learn contextual relationships
- Understand word order through positional encoding
- Process sequences in parallel (efficient)
- Scale to large datasets

### What is Training?

Training is the process of adjusting millions of parameters (weights) in the neural network to minimize prediction error:
1. Show the network examples from your data
2. Network makes predictions
3. Calculate how wrong the predictions are (loss)
4. Adjust weights to reduce error (backpropagation)
5. Repeat millions of times until the network learns patterns

### What Can It Learn?

The AI learns:
- **Patterns** - Common word sequences and phrases
- **Style** - Writing style from your training data
- **Knowledge** - Facts and information in the data
- **Context** - How to continue text based on context
- **Structure** - Grammar and sentence structure

What it **cannot** do:
- Learn from examples not in training data
- Understand meaning (it models patterns, not semantics)
- Reason beyond pattern matching
- Stay 100% on-topic without proper training

## 🚨 Important Notes

### No Content Filtering

This AI has **NO content filtering**. It will learn and generate based purely on your training data. You are responsible for:
- The training data you provide
- The content the model generates
- How the model is used

### Computational Requirements

- **CPU**: Training works on CPU but is slow
- **GPU**: Much faster training (10-100x speedup)
- **RAM**: 4GB minimum, 8GB+ recommended
- **Storage**: Models are 50MB-500MB depending on size

### Legal and Ethical Use

- Train only on data you have rights to use
- Generated content is your responsibility
- Respect copyright and intellectual property
- Use ethically and legally

## 🆘 Troubleshooting

**Training is very slow:**
- Reduce batch_size in config.ini
- Use smaller model (reduce embed_dim, num_layers)
- Install GPU version of PyTorch for massive speedup

**Out of memory:**
- Reduce batch_size
- Reduce max_seq_length
- Use smaller model

**Model generates gibberish:**
- Train for more epochs
- Increase training data
- Reduce temperature during generation
- Check data quality

**Model repeats itself:**
- Increase temperature
- Use top_k or top_p sampling
- Add more diverse training data

## 📖 Learn More

- `EXAMPLES.md` - More usage examples
- `CONTRIBUTING.md` - How to contribute
- `config.ini` - Configuration reference

## 🎉 You Built Real AI!

Congratulations! You now have a real neural network that you trained yourself. This is the same fundamental architecture used by large language models, just smaller and fully under your control.

Experiment, learn, and have fun! 🧠🚀
