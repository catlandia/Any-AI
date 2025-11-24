# Any-AI: Real Neural Network AI System

A complete AI system with **REAL neural networks** built from scratch, plus API wrapper capabilities.

## 🚀 Two Modes Available

### 1. Real Neural Network AI (NEW!) 🧠
**Train your own AI from scratch - NO API required!**
- Transformer-based language model (like GPT, but yours)
- Train on your own data
- No content filtering
- No API costs
- Complete control
- Multi-head attention, backpropagation, gradient descent
- [See README_AI.md for full details](README_AI.md)

### 2. API Wrapper Mode
**Use existing AI services (legacy)**
- OpenAI (GPT-4, GPT-3.5)
- Anthropic (Claude)
- Conversation memory
- Tool calling

## ✨ Real AI Features (NEW)

🧠 **Actual Neural Network**
- Transformer architecture with multi-head attention
- Positional encoding and feed-forward networks
- Layer normalization and dropout
- Built with PyTorch from scratch

🎓 **Real Training**
- Backpropagation and gradient descent
- Adam optimizer with gradient clipping
- Custom dataset support
- Checkpoint system

🎯 **Text Generation**
- Temperature sampling
- Top-K and Top-P (nucleus) sampling
- Streaming generation
- Interactive mode

⚙️ **No Restrictions**
- No content filtering
- No API limits
- Your data, your model
- Complete local control

## 🚀 Quick Start (Real AI)

### 1. Run the Installer

**Linux/Mac:**
```bash
./install.sh
```

**Windows:**
```cmd
install.bat
```

### 2. Start the Menu

```bash
source venv/bin/activate  # Windows: venv\Scripts\activate
python menu.py
```

### 3. Train Your AI

1. Select [1] Train New Model
2. System creates sample data automatically
3. Training begins (real backpropagation!)
4. Save your trained model
5. Generate text!

## 📖 Documentation

- **[README_AI.md](README_AI.md)** - Complete guide to the real AI system
- **[EXAMPLES.md](EXAMPLES.md)** - Usage examples for both modes
- **[CONTRIBUTING.md](CONTRIBUTING.md)** - Contribution guidelines

## 🎯 What You Get

### Real Neural Network
```
✓ Transformer architecture (multi-head attention)
✓ Train on your own data (any .txt files)
✓ Save/load trained models
✓ Generate text (temperature, top-k, top-p)
✓ No API needed
✓ No content filtering
✓ Complete control
```

### Technical Details
- **Architecture**: Multi-layer transformer with attention
- **Training**: Adam optimizer with backpropagation
- **Generation**: Autoregressive with sampling strategies
- **Framework**: PyTorch (built from scratch)
- **Size**: 5M-100M parameters (configurable)

## 📦 Installation (API Mode - Legacy)

For the API wrapper mode:

```bash
pip install -r requirements.txt
cp .env.example .env
# Add your API keys to .env
python main.py  # API mode
```

## 💻 Usage Examples

### Real AI (Recommended)

```python
from ai_core import TransformerLanguageModel, Tokenizer, TextGenerator
from ai_core.model_manager import ModelManager

# Load your trained model
manager = ModelManager()
model, tokenizer, config = manager.load_model('my_model')

# Generate text
generator = TextGenerator(model, tokenizer)
texts = generator.generate(
    prompt="Once upon a time",
    temperature=0.8,
    max_length=200
)
print(texts[0])
```

### Training Your Own Model

```python
from ai_core import TransformerLanguageModel, Tokenizer, Trainer
from ai_core.dataset import DatasetManager

# Load training data
dataset = DatasetManager()
texts = dataset.load_dataset()

# Build vocabulary
tokenizer = Tokenizer(vocab_size=10000)
tokenizer.build_vocab(texts)

# Create neural network
model = TransformerLanguageModel(
    vocab_size=len(tokenizer),
    embed_dim=256,
    num_layers=6
)

# Train with backpropagation
trainer = Trainer(model, tokenizer)
trainer.train(texts, epochs=10)
```

### API Mode (Legacy)

```python
from smart_ai import SmartAI

ai = SmartAI(provider="openai")
response = ai.chat("Hello!")
```

## 📁 Project Structure

```
Any-AI/
├── ai_core/                 # Real neural network implementation
│   ├── model.py            # Transformer architecture
│   ├── trainer.py          # Training engine (backpropagation)
│   ├── generator.py        # Text generation
│   ├── tokenizer.py        # Tokenization
│   └── dataset.py          # Dataset management
├── smart_ai/               # API wrapper (legacy)
├── menu.py                 # Easy-to-use menu system
├── install.sh/bat          # Automated installer
├── config.ini              # Configuration
├── README_AI.md            # Complete AI documentation
└── README.md               # This file
```

## ⚙️ Configuration

Edit `config.ini` to customize your AI:

```ini
[model]
embed_dim = 256         # Model size
num_layers = 6          # Depth
vocab_size = 10000      # Vocabulary

[training]
batch_size = 32
learning_rate = 0.0001
epochs = 10

[generation]
temperature = 0.8       # Creativity (0.1-2.0)
top_k = 50
top_p = 0.9
```

## License

MIT License - see LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
