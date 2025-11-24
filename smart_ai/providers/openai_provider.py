"""OpenAI provider implementation."""

from typing import List, Dict, Any
from .base import BaseProvider

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class OpenAIProvider(BaseProvider):
    """OpenAI API provider."""

    def __init__(self, api_key: str, config: Dict[str, Any]):
        """Initialize OpenAI provider."""
        super().__init__(api_key, config)

        if OpenAI is None:
            raise ImportError("openai package not installed. Run: pip install openai")

        self.client = OpenAI(api_key=api_key)
        self.model = config.get('model', 'gpt-4-turbo-preview')

    @property
    def name(self) -> str:
        """Return provider name."""
        return "OpenAI"

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Send a chat request to OpenAI."""
        try:
            response = self.client.chat.completions.create(
                model=kwargs.get('model', self.model),
                messages=messages,
                temperature=kwargs.get('temperature', self.temperature),
                max_tokens=kwargs.get('max_tokens', self.max_tokens),
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error communicating with OpenAI: {str(e)}"

    def chat_stream(self, messages: List[Dict[str, str]], **kwargs):
        """Stream a chat response from OpenAI."""
        try:
            stream = self.client.chat.completions.create(
                model=kwargs.get('model', self.model),
                messages=messages,
                temperature=kwargs.get('temperature', self.temperature),
                max_tokens=kwargs.get('max_tokens', self.max_tokens),
                stream=True,
            )

            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"Error streaming from OpenAI: {str(e)}"

    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        return [
            'gpt-4-turbo-preview',
            'gpt-4',
            'gpt-3.5-turbo',
            'gpt-3.5-turbo-16k',
        ]
