"""Anthropic (Claude) provider implementation."""

from typing import List, Dict, Any
from .base import BaseProvider

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None


class AnthropicProvider(BaseProvider):
    """Anthropic Claude API provider."""

    def __init__(self, api_key: str, config: Dict[str, Any]):
        """Initialize Anthropic provider."""
        super().__init__(api_key, config)

        if Anthropic is None:
            raise ImportError("anthropic package not installed. Run: pip install anthropic")

        self.client = Anthropic(api_key=api_key)
        self.model = config.get('model', 'claude-3-5-sonnet-20241022')

    @property
    def name(self) -> str:
        """Return provider name."""
        return "Anthropic"

    def _convert_messages(self, messages: List[Dict[str, str]]) -> tuple:
        """Convert messages to Anthropic format (system separate from messages)."""
        system = None
        chat_messages = []

        for msg in messages:
            if msg['role'] == 'system':
                system = msg['content']
            else:
                chat_messages.append({
                    'role': msg['role'],
                    'content': msg['content']
                })

        return system, chat_messages

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Send a chat request to Anthropic."""
        try:
            system, chat_messages = self._convert_messages(messages)

            params = {
                'model': kwargs.get('model', self.model),
                'messages': chat_messages,
                'temperature': kwargs.get('temperature', self.temperature),
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
            }

            if system:
                params['system'] = system

            response = self.client.messages.create(**params)
            return response.content[0].text
        except Exception as e:
            return f"Error communicating with Anthropic: {str(e)}"

    def chat_stream(self, messages: List[Dict[str, str]], **kwargs):
        """Stream a chat response from Anthropic."""
        try:
            system, chat_messages = self._convert_messages(messages)

            params = {
                'model': kwargs.get('model', self.model),
                'messages': chat_messages,
                'temperature': kwargs.get('temperature', self.temperature),
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
            }

            if system:
                params['system'] = system

            with self.client.messages.stream(**params) as stream:
                for text in stream.text_stream:
                    yield text
        except Exception as e:
            yield f"Error streaming from Anthropic: {str(e)}"

    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        return [
            'claude-3-5-sonnet-20241022',
            'claude-3-opus-20240229',
            'claude-3-sonnet-20240229',
            'claude-3-haiku-20240307',
        ]
