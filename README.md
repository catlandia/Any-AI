# Any-AI: Smart AI Assistant

A powerful, flexible AI assistant that can work with multiple AI providers, maintain conversation context, execute tools, and perform intelligent tasks.

## Features

🧠 **Multi-Provider Support**
- OpenAI (GPT-4, GPT-3.5)
- Anthropic (Claude)
- Extensible architecture for adding more providers

🎯 **Smart Capabilities**
- Conversation memory and context awareness
- Function/tool calling
- Web search integration
- Code execution
- File operations
- Smart response generation

⚡ **Easy to Use**
- Simple CLI interface
- Configuration via environment variables
- Conversation history management
- Interactive and single-query modes

## Installation

1. Clone the repository:
```bash
git clone https://github.com/catlandia/Any-AI.git
cd Any-AI
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your API keys in `.env`:
```bash
cp .env.example .env
# Edit .env with your API keys
```

## Quick Start

### Interactive Mode
```bash
python main.py
```

### Single Query
```bash
python main.py --query "Explain quantum computing in simple terms"
```

### With Specific Provider
```bash
python main.py --provider anthropic
```

## Configuration

Create a `.env` file with your API keys:

```env
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
```

## Usage Examples

### Basic Conversation
```python
from smart_ai import SmartAI

ai = SmartAI(provider="openai")
response = ai.chat("What's the weather like?")
print(response)
```

### With Tools
```python
ai = SmartAI(provider="anthropic", enable_tools=True)
response = ai.chat("Search the web for latest AI news")
```

### Custom Configuration
```python
config = {
    "temperature": 0.7,
    "max_tokens": 2000,
    "memory_size": 10
}
ai = SmartAI(provider="openai", config=config)
```

## Architecture

```
Any-AI/
├── smart_ai/
│   ├── __init__.py
│   ├── core.py          # Main AI engine
│   ├── providers/       # AI provider implementations
│   ├── tools/          # Tool/function implementations
│   ├── memory.py       # Conversation memory
│   └── config.py       # Configuration management
├── main.py             # CLI interface
├── requirements.txt    # Dependencies
└── README.md          # This file
```

## Advanced Features

### Custom Tools
Add your own tools by extending the `Tool` class:

```python
from smart_ai.tools import Tool

class CustomTool(Tool):
    def execute(self, params):
        # Your tool logic here
        return result
```

### Memory Management
The AI maintains conversation context automatically:

```python
ai = SmartAI(provider="openai", memory_size=20)
ai.chat("My name is Alice")
ai.chat("What's my name?")  # AI remembers!
```

## License

MIT License - see LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
