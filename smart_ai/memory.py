"""Memory management for conversation context."""

from typing import List, Dict, Any
from collections import deque


class ConversationMemory:
    """Manages conversation history and context."""

    def __init__(self, max_size: int = 10):
        """Initialize memory with maximum size."""
        self.max_size = max_size
        self.messages: deque = deque(maxlen=max_size * 2)  # *2 for user+assistant pairs
        self.metadata: Dict[str, Any] = {}

    def add_message(self, role: str, content: str):
        """Add a message to memory."""
        self.messages.append({
            "role": role,
            "content": content
        })

    def add_user_message(self, content: str):
        """Add a user message to memory."""
        self.add_message("user", content)

    def add_assistant_message(self, content: str):
        """Add an assistant message to memory."""
        self.add_message("assistant", content)

    def get_messages(self) -> List[Dict[str, str]]:
        """Get all messages in memory."""
        return list(self.messages)

    def get_recent_context(self, n: int = 5) -> List[Dict[str, str]]:
        """Get the n most recent message pairs."""
        return list(self.messages)[-n*2:]

    def clear(self):
        """Clear all messages from memory."""
        self.messages.clear()

    def set_metadata(self, key: str, value: Any):
        """Store metadata about the conversation."""
        self.metadata[key] = value

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Retrieve metadata."""
        return self.metadata.get(key, default)

    def get_summary(self) -> str:
        """Get a summary of the conversation."""
        message_count = len(self.messages)
        return f"Memory: {message_count} messages (max: {self.max_size * 2})"

    def __len__(self) -> int:
        """Return the number of messages in memory."""
        return len(self.messages)

    def __str__(self) -> str:
        """String representation of memory."""
        return self.get_summary()
