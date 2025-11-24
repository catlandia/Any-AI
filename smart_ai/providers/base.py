"""Base provider interface."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class BaseProvider(ABC):
    """Abstract base class for AI providers."""

    def __init__(self, api_key: str, config: Dict[str, Any]):
        """Initialize provider with API key and configuration."""
        self.api_key = api_key
        self.config = config
        self.temperature = config.get('temperature', 0.7)
        self.max_tokens = config.get('max_tokens', 2000)

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Send a chat request to the AI provider.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            **kwargs: Additional provider-specific parameters

        Returns:
            The AI's response as a string
        """
        pass

    @abstractmethod
    def chat_stream(self, messages: List[Dict[str, str]], **kwargs):
        """
        Stream a chat response from the AI provider.

        Args:
            messages: List of message dictionaries
            **kwargs: Additional parameters

        Yields:
            Chunks of the response
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the provider name."""
        pass

    def set_temperature(self, temperature: float):
        """Set the temperature parameter."""
        self.temperature = temperature

    def set_max_tokens(self, max_tokens: int):
        """Set the max tokens parameter."""
        self.max_tokens = max_tokens
