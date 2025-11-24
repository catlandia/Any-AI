@echo off
REM Any-AI Installer Script for Windows
REM Installs a real AI system with neural network training capabilities

echo ========================================
echo    Any-AI Installation Script
echo    Real Neural Network AI System
echo ========================================
echo.

REM Check Python
echo [1/6] Checking Python version...
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed
    echo Please install Python 3.8 or higher from python.org
    pause
    exit /b 1
)
echo ✓ Python found

REM Create virtual environment
echo.
echo [2/6] Creating virtual environment...
if exist venv (
    echo Virtual environment already exists
    set /p REPLY="Do you want to recreate it? (y/n): "
    if /i "%REPLY%"=="y" (
        rmdir /s /q venv
        python -m venv venv
        echo ✓ Virtual environment recreated
    )
) else (
    python -m venv venv
    echo ✓ Virtual environment created
)

REM Activate virtual environment
echo.
echo [3/6] Activating virtual environment...
call venv\Scripts\activate.bat
echo ✓ Virtual environment activated

REM Upgrade pip
echo.
echo [4/6] Upgrading pip...
python -m pip install --upgrade pip --quiet
echo ✓ pip upgraded

REM Install dependencies
echo.
echo [5/6] Installing dependencies...
echo This may take a few minutes...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
pip install numpy colorama tqdm rich --quiet
echo ✓ Core dependencies installed

REM Create directories
echo.
echo [6/6] Setting up directories...
if not exist data\training mkdir data\training
if not exist data\datasets mkdir data\datasets
if not exist models\checkpoints mkdir models\checkpoints
if not exist logs mkdir logs
echo ✓ Directories created

REM Create default configuration
echo.
echo Creating default configuration...
(
echo [model]
echo embed_dim = 256
echo num_heads = 8
echo num_layers = 6
echo vocab_size = 10000
echo max_seq_length = 512
echo dropout = 0.1
echo.
echo [training]
echo batch_size = 32
echo learning_rate = 0.0001
echo epochs = 10
echo save_every = 100
echo log_every = 10
echo.
echo [generation]
echo temperature = 0.8
echo top_k = 50
echo top_p = 0.9
echo max_length = 200
) > config.ini
echo ✓ Configuration file created

echo.
echo ========================================
echo ✓ Installation Complete!
echo ========================================
echo.
echo To get started:
echo 1. Activate the virtual environment: venv\Scripts\activate
echo 2. Run the AI: python menu.py
echo.
echo Features:
echo   • Real neural network (Transformer architecture)
echo   • Custom training on your data
echo   • Text generation
echo   • No content filtering
echo   • Model saving/loading
echo.
echo Enjoy your AI! 🧠
pause
