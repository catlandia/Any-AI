# Contributing to Any-AI

Thank you for your interest in contributing to Any-AI! This document provides guidelines and instructions for contributing.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/Any-AI.git`
3. Create a new branch: `git checkout -b feature/your-feature-name`
4. Make your changes
5. Test your changes thoroughly
6. Commit with clear messages: `git commit -m "Add feature: description"`
7. Push to your fork: `git push origin feature/your-feature-name`
8. Open a Pull Request

## Development Setup

```bash
# Clone the repository
git clone https://github.com/catlandia/Any-AI.git
cd Any-AI

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys

# Run the application
python main.py
```

## Code Style

- Follow PEP 8 guidelines for Python code
- Use type hints where appropriate
- Write docstrings for all classes and functions
- Keep functions focused and concise
- Use meaningful variable names

## Adding New Features

### Adding a New AI Provider

1. Create a new file in `smart_ai/providers/`
2. Extend the `BaseProvider` class
3. Implement required methods: `chat()`, `chat_stream()`, `name`
4. Update `smart_ai/providers/__init__.py`
5. Add configuration support in `config.py`
6. Update documentation

Example:
```python
from .base import BaseProvider

class NewProvider(BaseProvider):
    def __init__(self, api_key: str, config: dict):
        super().__init__(api_key, config)
        # Initialize your provider

    @property
    def name(self) -> str:
        return "NewProvider"

    def chat(self, messages: list, **kwargs) -> str:
        # Implement chat logic
        pass

    def chat_stream(self, messages: list, **kwargs):
        # Implement streaming logic
        pass
```

### Adding a New Tool

1. Create a new file in `smart_ai/tools/`
2. Extend the `BaseTool` class
3. Implement required methods: `name`, `description`, `execute()`
4. Update `smart_ai/tools/__init__.py`
5. Register the tool in `core.py`'s `_initialize_tools()`
6. Update documentation

Example:
```python
from .base import BaseTool

class MyTool(BaseTool):
    @property
    def name(self) -> str:
        return "my_tool"

    @property
    def description(self) -> str:
        return "Description of what the tool does"

    def execute(self, **kwargs):
        # Tool logic here
        return result
```

## Testing

Before submitting a PR, test your changes:

```bash
# Test with OpenAI
python main.py --provider openai --query "Test query"

# Test with Anthropic
python main.py --provider anthropic --query "Test query"

# Test interactive mode
python main.py
```

## Pull Request Guidelines

- **Title**: Use a clear, descriptive title
- **Description**: Explain what changes you made and why
- **Testing**: Describe how you tested your changes
- **Documentation**: Update relevant documentation
- **Small PRs**: Keep PRs focused on a single feature or fix

## Reporting Bugs

When reporting bugs, include:

1. **Description**: Clear description of the issue
2. **Steps to Reproduce**: Detailed steps to reproduce the bug
3. **Expected Behavior**: What you expected to happen
4. **Actual Behavior**: What actually happened
5. **Environment**: OS, Python version, provider used
6. **Logs**: Any relevant error messages or logs

## Feature Requests

We welcome feature requests! Please:

1. Check if the feature already exists or is planned
2. Clearly describe the feature and its use case
3. Explain why it would be valuable
4. Provide examples if possible

## Code of Conduct

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on constructive feedback
- Respect differing opinions and experiences

## Questions?

Feel free to open an issue for questions about:
- How to use Any-AI
- How to contribute
- Implementation details
- Feature suggestions

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
