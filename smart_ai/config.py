"""Configuration management for Smart AI."""

import os
from typing import Optional, Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Configuration manager for Smart AI."""

    def __init__(self, **kwargs):
        """Initialize configuration with optional overrides."""
        # API Keys
        self.openai_api_key = kwargs.get('openai_api_key') or os.getenv('OPENAI_API_KEY')
        self.anthropic_api_key = kwargs.get('anthropic_api_key') or os.getenv('ANTHROPIC_API_KEY')
        self.serper_api_key = kwargs.get('serper_api_key') or os.getenv('SERPER_API_KEY')

        # Provider settings
        self.default_provider = kwargs.get('provider') or os.getenv('DEFAULT_PROVIDER', 'openai')

        # AI settings
        self.temperature = float(kwargs.get('temperature', os.getenv('DEFAULT_TEMPERATURE', 0.7)))
        self.max_tokens = int(kwargs.get('max_tokens', os.getenv('DEFAULT_MAX_TOKENS', 2000)))
        self.memory_size = int(kwargs.get('memory_size', os.getenv('MEMORY_SIZE', 10)))

        # Feature flags
        self.enable_tools = kwargs.get('enable_tools', True)
        self.enable_memory = kwargs.get('enable_memory', True)

    def validate(self, provider: str) -> bool:
        """Validate that required API keys are present."""
        if provider == 'openai' and not self.openai_api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY in .env")
        if provider == 'anthropic' and not self.anthropic_api_key:
            raise ValueError("Anthropic API key not found. Set ANTHROPIC_API_KEY in .env")
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'provider': self.default_provider,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'memory_size': self.memory_size,
            'enable_tools': self.enable_tools,
            'enable_memory': self.enable_memory,
        }
