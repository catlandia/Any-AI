#!/bin/bash

# Any-AI Installer Script
# Installs a real AI system with neural network training capabilities

echo "========================================"
echo "   Any-AI Installation Script"
echo "   Real Neural Network AI System"
echo "========================================"
echo ""

# Check Python version
echo "[1/6] Checking Python version..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Error: Python 3 is not installed"
    echo "Please install Python 3.8 or higher"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "✓ Found Python $PYTHON_VERSION"

# Create virtual environment
echo ""
echo "[2/6] Creating virtual environment..."
if [ -d "venv" ]; then
    echo "⚠ Virtual environment already exists"
    read -p "Do you want to recreate it? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf venv
        python3 -m venv venv
        echo "✓ Virtual environment recreated"
    fi
else
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo ""
echo "[3/6] Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"

# Upgrade pip
echo ""
echo "[4/6] Upgrading pip..."
pip install --upgrade pip --quiet
echo "✓ pip upgraded"

# Install dependencies
echo ""
echo "[5/6] Installing dependencies..."
echo "This may take a few minutes..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
pip install numpy colorama tqdm rich --quiet
echo "✓ Core dependencies installed"

# Create necessary directories
echo ""
echo "[6/6] Setting up directories..."
mkdir -p data/training
mkdir -p data/datasets
mkdir -p models/checkpoints
mkdir -p logs
echo "✓ Directories created"

# Create default configuration
echo ""
echo "Creating default configuration..."
cat > config.ini << 'EOF'
[model]
embed_dim = 256
num_heads = 8
num_layers = 6
vocab_size = 10000
max_seq_length = 512
dropout = 0.1

[training]
batch_size = 32
learning_rate = 0.0001
epochs = 10
save_every = 100
log_every = 10

[generation]
temperature = 0.8
top_k = 50
top_p = 0.9
max_length = 200
EOF
echo "✓ Configuration file created"

echo ""
echo "========================================"
echo "✓ Installation Complete!"
echo "========================================"
echo ""
echo "To get started:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Run the AI: python menu.py"
echo ""
echo "Features:"
echo "  • Real neural network (Transformer architecture)"
echo "  • Custom training on your data"
echo "  • Text generation"
echo "  • No content filtering"
echo "  • Model saving/loading"
echo ""
echo "Enjoy your AI! 🧠"
