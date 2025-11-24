#!/usr/bin/env python3
"""
Example script demonstrating Smart AI usage.
"""

from smart_ai import SmartAI


def basic_example():
    """Basic conversation example."""
    print("=== Basic Example ===\n")

    # Initialize AI
    ai = SmartAI(provider="openai")

    # Simple chat
    response = ai.chat("Hello! What can you help me with?")
    print(f"AI: {response}\n")

    # Follow-up with memory
    response = ai.chat("What did I just ask you?")
    print(f"AI: {response}\n")


def tool_example():
    """Example using tools."""
    print("\n=== Tool Example ===\n")

    # Initialize with tools enabled
    ai = SmartAI(provider="openai", enable_tools=True)

    # Ask for a calculation
    response = ai.chat("What is 12345 * 67890?")
    print(f"AI: {response}\n")


def custom_config_example():
    """Example with custom configuration."""
    print("\n=== Custom Configuration ===\n")

    config = {
        "temperature": 0.9,  # More creative
        "max_tokens": 1000,
        "memory_size": 5
    }

    ai = SmartAI(provider="openai", config=config)

    response = ai.chat("Write a creative opening line for a sci-fi story")
    print(f"AI: {response}\n")

    # Check configuration
    info = ai.get_provider_info()
    print(f"Current config: {info}\n")


def provider_switching_example():
    """Example of switching providers."""
    print("\n=== Provider Switching ===\n")

    ai = SmartAI(provider="openai")

    # Chat with OpenAI
    ai.chat("Remember: my favorite color is blue")

    print("Switching to Anthropic...\n")

    # Switch provider (memory is preserved!)
    try:
        ai.switch_provider("anthropic")
        response = ai.chat("What's my favorite color?")
        print(f"AI (Claude): {response}\n")
    except ValueError as e:
        print(f"Note: {e}")
        print("Configure ANTHROPIC_API_KEY in .env to test provider switching\n")


def main():
    """Run all examples."""
    print("=" * 60)
    print("Smart AI - Example Script")
    print("=" * 60)

    try:
        basic_example()
        tool_example()
        custom_config_example()
        provider_switching_example()

        print("=" * 60)
        print("Examples completed!")
        print("Try running: python main.py")
        print("=" * 60)

    except ValueError as e:
        print(f"\nError: {e}")
        print("\nMake sure to:")
        print("1. Copy .env.example to .env")
        print("2. Add your API keys to .env")
        print("3. Install requirements: pip install -r requirements.txt")
    except Exception as e:
        print(f"\nUnexpected error: {e}")


if __name__ == "__main__":
    main()
