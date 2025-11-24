# Smart AI Examples

## Basic Usage

### Interactive Chat
```bash
python main.py
```

Start chatting with the AI in interactive mode. The AI will remember your conversation context.

### Single Query
```bash
python main.py --query "What is the capital of France?"
```

Get a quick answer without entering interactive mode.

### Choose Provider
```bash
# Use OpenAI
python main.py --provider openai

# Use Anthropic (Claude)
python main.py --provider anthropic
```

## Python API Usage

### Simple Conversation
```python
from smart_ai import SmartAI

# Initialize with OpenAI
ai = SmartAI(provider="openai")

# Chat
response = ai.chat("Hello! How are you?")
print(response)

# Continue conversation (memory is maintained)
response = ai.chat("What did I just say?")
print(response)  # AI remembers previous context
```

### Using Different Providers
```python
from smart_ai import SmartAI

# OpenAI GPT-4
ai_gpt = SmartAI(provider="openai")
response = ai_gpt.chat("Explain quantum computing")

# Anthropic Claude
ai_claude = SmartAI(provider="anthropic")
response = ai_claude.chat("Explain quantum computing")

# Compare responses!
```

### Custom Configuration
```python
from smart_ai import SmartAI

config = {
    "temperature": 0.9,      # More creative
    "max_tokens": 3000,      # Longer responses
    "memory_size": 20        # Remember more context
}

ai = SmartAI(provider="openai", config=config)
```

### Managing Memory
```python
from smart_ai import SmartAI

ai = SmartAI()

# Chat with memory
ai.chat("My favorite color is blue")
ai.chat("What's my favorite color?")  # AI remembers!

# Check memory status
print(ai.get_memory_summary())

# Clear memory
ai.clear_memory()
```

### Using Tools
```python
from smart_ai import SmartAI

ai = SmartAI(enable_tools=True)

# Web search (automatically detected)
response = ai.chat("Search for the latest news about AI")

# Calculator (automatically detected)
response = ai.chat("Calculate 1234 * 5678")

# Get available tools
tools = ai.get_available_tools()
print(f"Available tools: {tools}")
```

### Without Tools
```python
from smart_ai import SmartAI

# Disable tools for faster, simpler responses
ai = SmartAI(enable_tools=False)
response = ai.chat("Hello!")
```

### Switching Providers Mid-Conversation
```python
from smart_ai import SmartAI

ai = SmartAI(provider="openai")
ai.chat("Remember: my name is Alice")

# Switch to Claude
ai.switch_provider("anthropic")
ai.chat("What's my name?")  # Memory is preserved!
```

### Adjusting Parameters
```python
from smart_ai import SmartAI

ai = SmartAI()

# Make responses more deterministic
ai.set_temperature(0.2)

# Allow longer responses
ai.set_max_tokens(4000)

# Get current settings
info = ai.get_provider_info()
print(info)
```

### Streaming Responses
```python
from smart_ai import SmartAI

ai = SmartAI()

# Stream response word by word
for chunk in ai.chat("Write a short story", stream=True):
    print(chunk, end="", flush=True)
```

## Advanced Examples

### Multi-Turn Conversation
```python
from smart_ai import SmartAI

ai = SmartAI(provider="anthropic")

# Have a complex conversation
ai.chat("I'm planning a trip to Japan")
ai.chat("What are the best places to visit in Tokyo?")
ai.chat("How about food recommendations?")
ai.chat("And what's the best time to visit?")

# The AI maintains context throughout
```

### Custom System Prompt (Advanced)
```python
from smart_ai import SmartAI

ai = SmartAI()

# Modify the system prompt for specialized behavior
ai.system_prompt = """You are a Python programming expert.
Always provide code examples in your responses.
Be concise and focus on best practices."""

response = ai.chat("How do I read a CSV file?")
```

### Error Handling
```python
from smart_ai import SmartAI

try:
    ai = SmartAI(provider="openai")
    response = ai.chat("Hello!")
    print(response)
except ValueError as e:
    print(f"Configuration error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

### Building a Chatbot
```python
from smart_ai import SmartAI

class MyChatbot:
    def __init__(self):
        self.ai = SmartAI(
            provider="anthropic",
            config={"temperature": 0.7}
        )

    def respond(self, user_message):
        """Get a response from the chatbot."""
        return self.ai.chat(user_message)

    def reset(self):
        """Reset the conversation."""
        self.ai.clear_memory()

# Use it
bot = MyChatbot()
print(bot.respond("Hello!"))
print(bot.respond("Tell me a joke"))
bot.reset()
```

## Tips and Best Practices

1. **Use appropriate temperature:**
   - 0.0-0.3: Focused, deterministic responses
   - 0.4-0.7: Balanced creativity and coherence
   - 0.8-1.0: More creative and varied responses

2. **Memory management:**
   - Clear memory when changing topics
   - Larger memory_size for complex conversations
   - Monitor memory usage with `get_memory_summary()`

3. **Provider selection:**
   - OpenAI GPT-4: Great for reasoning and analysis
   - Anthropic Claude: Excellent for creative writing and nuanced understanding

4. **Tool usage:**
   - Enable tools only when needed
   - Tools add latency but provide powerful capabilities

5. **Error handling:**
   - Always handle API errors gracefully
   - Check API keys are configured before use
