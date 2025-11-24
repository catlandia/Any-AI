"""Core Smart AI engine."""

from typing import Optional, Dict, Any, List
from .config import Config
from .memory import ConversationMemory
from .providers import OpenAIProvider, AnthropicProvider
from .tools import WebSearchTool, CalculatorTool


class SmartAI:
    """
    Smart AI Assistant with multi-provider support, memory, and tools.

    This is the main interface for interacting with the AI.
    """

    def __init__(
        self,
        provider: str = None,
        config: Optional[Dict[str, Any]] = None,
        enable_tools: bool = True,
        enable_memory: bool = True,
    ):
        """
        Initialize Smart AI.

        Args:
            provider: AI provider to use ('openai' or 'anthropic')
            config: Optional configuration dictionary
            enable_tools: Whether to enable tool usage
            enable_memory: Whether to enable conversation memory
        """
        # Load configuration
        self.config = Config(**(config or {}))
        if provider:
            self.config.default_provider = provider

        # Validate configuration
        self.config.validate(self.config.default_provider)

        # Initialize provider
        self.provider = self._initialize_provider(self.config.default_provider)

        # Initialize memory
        self.memory = None
        if enable_memory:
            self.memory = ConversationMemory(max_size=self.config.memory_size)

        # Initialize tools
        self.tools = {}
        if enable_tools:
            self._initialize_tools()

        # System prompt
        self.system_prompt = self._get_system_prompt()

    def _initialize_provider(self, provider_name: str):
        """Initialize the AI provider."""
        provider_config = self.config.to_dict()

        if provider_name == 'openai':
            return OpenAIProvider(
                api_key=self.config.openai_api_key,
                config=provider_config
            )
        elif provider_name == 'anthropic':
            return AnthropicProvider(
                api_key=self.config.anthropic_api_key,
                config=provider_config
            )
        else:
            raise ValueError(f"Unknown provider: {provider_name}")

    def _initialize_tools(self):
        """Initialize available tools."""
        self.tools['web_search'] = WebSearchTool(self.config.serper_api_key)
        self.tools['calculator'] = CalculatorTool()

    def _get_system_prompt(self) -> str:
        """Get the system prompt for the AI."""
        prompt = """You are a smart AI assistant with access to various tools and capabilities.

You are helpful, intelligent, and can maintain context throughout the conversation.
When asked to search for information, use the web_search tool.
When asked to perform calculations, use the calculator tool.

Always provide clear, accurate, and helpful responses."""

        if self.tools:
            tool_list = ", ".join(self.tools.keys())
            prompt += f"\n\nAvailable tools: {tool_list}"

        return prompt

    def _build_messages(self, user_message: str) -> List[Dict[str, str]]:
        """Build message list including system prompt and history."""
        messages = [{"role": "system", "content": self.system_prompt}]

        # Add conversation history if memory is enabled
        if self.memory:
            messages.extend(self.memory.get_messages())

        # Add current user message
        messages.append({"role": "user", "content": user_message})

        return messages

    def _detect_tool_request(self, user_message: str) -> Optional[tuple]:
        """
        Simple tool detection based on keywords.

        Returns:
            Tuple of (tool_name, query) if tool detected, None otherwise
        """
        message_lower = user_message.lower()

        # Web search detection
        if any(keyword in message_lower for keyword in ['search', 'look up', 'find information', 'google']):
            return ('web_search', user_message)

        # Calculator detection
        if any(keyword in message_lower for keyword in ['calculate', 'compute', 'what is', 'how much']):
            # Check if it looks like a math problem
            if any(char in user_message for char in ['+', '-', '*', '/', '=', '%']):
                return ('calculator', user_message)

        return None

    def chat(self, message: str, stream: bool = False, use_tools: bool = True) -> str:
        """
        Send a message to the AI and get a response.

        Args:
            message: User message
            stream: Whether to stream the response
            use_tools: Whether to allow tool usage

        Returns:
            AI response
        """
        # Check if we should use a tool
        tool_result = None
        if use_tools and self.tools:
            tool_request = self._detect_tool_request(message)
            if tool_request:
                tool_name, query = tool_request
                if tool_name in self.tools:
                    tool_result = self.tools[tool_name].execute(query=query if tool_name == 'web_search' else query)

        # Build messages
        messages = self._build_messages(message)

        # If we have a tool result, add it to the context
        if tool_result:
            messages.append({
                "role": "user",
                "content": f"Tool result: {tool_result}"
            })

        # Get response from provider
        if stream:
            return self._chat_stream(messages, message)
        else:
            response = self.provider.chat(messages)

            # Update memory
            if self.memory:
                self.memory.add_user_message(message)
                self.memory.add_assistant_message(response)

            return response

    def _chat_stream(self, messages: List[Dict[str, str]], original_message: str):
        """Stream a chat response."""
        full_response = ""

        for chunk in self.provider.chat_stream(messages):
            full_response += chunk
            yield chunk

        # Update memory after streaming completes
        if self.memory:
            self.memory.add_user_message(original_message)
            self.memory.add_assistant_message(full_response)

    def clear_memory(self):
        """Clear conversation memory."""
        if self.memory:
            self.memory.clear()

    def get_memory_summary(self) -> str:
        """Get a summary of the conversation memory."""
        if self.memory:
            return str(self.memory)
        return "Memory disabled"

    def switch_provider(self, provider_name: str):
        """Switch to a different AI provider."""
        self.config.validate(provider_name)
        self.provider = self._initialize_provider(provider_name)
        self.config.default_provider = provider_name

    def get_provider_info(self) -> Dict[str, Any]:
        """Get information about the current provider."""
        return {
            "name": self.provider.name,
            "temperature": self.provider.temperature,
            "max_tokens": self.provider.max_tokens,
        }

    def set_temperature(self, temperature: float):
        """Set the temperature parameter."""
        self.provider.set_temperature(temperature)
        self.config.temperature = temperature

    def set_max_tokens(self, max_tokens: int):
        """Set the max tokens parameter."""
        self.provider.set_max_tokens(max_tokens)
        self.config.max_tokens = max_tokens

    def get_available_tools(self) -> List[str]:
        """Get list of available tools."""
        return list(self.tools.keys())

    def __repr__(self) -> str:
        """String representation of Smart AI."""
        return f"SmartAI(provider={self.provider.name}, memory={bool(self.memory)}, tools={len(self.tools)})"
