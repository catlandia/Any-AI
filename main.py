#!/usr/bin/env python3
"""
Main CLI interface for Smart AI Assistant.
"""

import sys
import argparse
from typing import Optional

try:
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.prompt import Prompt
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

from smart_ai import SmartAI


class CLI:
    """Command-line interface for Smart AI."""

    def __init__(self, provider: str = None, enable_tools: bool = True):
        """Initialize CLI."""
        self.console = Console() if RICH_AVAILABLE else None
        self.ai = None
        self.provider = provider
        self.enable_tools = enable_tools

    def print(self, message: str, style: str = None):
        """Print a message with optional styling."""
        if self.console:
            if style:
                self.console.print(message, style=style)
            else:
                self.console.print(message)
        else:
            print(message)

    def print_markdown(self, content: str):
        """Print markdown content."""
        if self.console:
            self.console.print(Markdown(content))
        else:
            print(content)

    def print_panel(self, message: str, title: str = None, style: str = "blue"):
        """Print a message in a panel."""
        if self.console:
            self.console.print(Panel(message, title=title, border_style=style))
        else:
            if title:
                print(f"\n=== {title} ===")
            print(message)
            print()

    def initialize_ai(self):
        """Initialize the AI instance."""
        try:
            self.ai = SmartAI(
                provider=self.provider,
                enable_tools=self.enable_tools,
                enable_memory=True
            )
            provider_info = self.ai.get_provider_info()
            self.print(
                f"✓ Initialized {provider_info['name']} "
                f"(temp: {provider_info['temperature']}, "
                f"max_tokens: {provider_info['max_tokens']})",
                style="green"
            )
            return True
        except ValueError as e:
            self.print(f"✗ Error: {str(e)}", style="red")
            self.print("\nMake sure to:", style="yellow")
            self.print("1. Copy .env.example to .env")
            self.print("2. Add your API keys to .env")
            self.print("3. Install requirements: pip install -r requirements.txt")
            return False
        except Exception as e:
            self.print(f"✗ Unexpected error: {str(e)}", style="red")
            return False

    def print_welcome(self):
        """Print welcome message."""
        welcome = """
# 🧠 Smart AI Assistant

Welcome! I'm a smart AI assistant with:
- 💬 Conversation memory
- 🔧 Tool capabilities (web search, calculator)
- 🔄 Multi-provider support (OpenAI, Anthropic)

**Commands:**
- `/help` - Show available commands
- `/clear` - Clear conversation memory
- `/info` - Show current configuration
- `/exit` or `/quit` - Exit the program

Type your message to start chatting!
"""
        if self.console:
            self.console.clear()
        self.print_markdown(welcome)

    def print_help(self):
        """Print help message."""
        help_text = """
**Available Commands:**
- `/help` - Show this help message
- `/clear` - Clear conversation memory
- `/info` - Show current configuration and stats
- `/provider <name>` - Switch provider (openai/anthropic)
- `/temp <value>` - Set temperature (0.0-1.0)
- `/tokens <value>` - Set max tokens
- `/tools` - List available tools
- `/exit` or `/quit` - Exit the program

**Tips:**
- Ask me to search the web for information
- Request calculations or math problems
- Have natural conversations - I remember context!
"""
        self.print_markdown(help_text)

    def handle_command(self, command: str) -> bool:
        """
        Handle special commands.

        Returns:
            True if should continue, False if should exit
        """
        command = command.strip().lower()

        if command in ['/exit', '/quit']:
            self.print("👋 Goodbye!", style="cyan")
            return False

        elif command == '/help':
            self.print_help()

        elif command == '/clear':
            self.ai.clear_memory()
            self.print("✓ Memory cleared", style="green")

        elif command == '/info':
            provider_info = self.ai.get_provider_info()
            memory_info = self.ai.get_memory_summary()
            tools = ", ".join(self.ai.get_available_tools())
            info = f"""**Current Configuration:**
- Provider: {provider_info['name']}
- Temperature: {provider_info['temperature']}
- Max Tokens: {provider_info['max_tokens']}
- {memory_info}
- Tools: {tools}"""
            self.print_markdown(info)

        elif command == '/tools':
            tools = self.ai.get_available_tools()
            self.print(f"Available tools: {', '.join(tools)}", style="cyan")

        elif command.startswith('/provider '):
            provider = command.split()[1]
            try:
                self.ai.switch_provider(provider)
                self.print(f"✓ Switched to {provider}", style="green")
            except Exception as e:
                self.print(f"✗ Error: {str(e)}", style="red")

        elif command.startswith('/temp '):
            try:
                temp = float(command.split()[1])
                self.ai.set_temperature(temp)
                self.print(f"✓ Temperature set to {temp}", style="green")
            except ValueError:
                self.print("✗ Invalid temperature value", style="red")

        elif command.startswith('/tokens '):
            try:
                tokens = int(command.split()[1])
                self.ai.set_max_tokens(tokens)
                self.print(f"✓ Max tokens set to {tokens}", style="green")
            except ValueError:
                self.print("✗ Invalid token value", style="red")

        else:
            self.print(f"✗ Unknown command: {command}", style="red")
            self.print("Type /help for available commands")

        return True

    def interactive_mode(self):
        """Run in interactive mode."""
        self.print_welcome()

        if not self.initialize_ai():
            return

        self.print()

        while True:
            try:
                # Get user input
                if self.console:
                    user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")
                else:
                    user_input = input("\nYou: ")

                if not user_input.strip():
                    continue

                # Handle commands
                if user_input.startswith('/'):
                    if not self.handle_command(user_input):
                        break
                    continue

                # Get AI response
                self.print("\n[bold green]AI[/bold green]:", style="green")
                response = self.ai.chat(user_input)
                self.print_markdown(response)

            except KeyboardInterrupt:
                self.print("\n\n👋 Goodbye!", style="cyan")
                break
            except EOFError:
                break
            except Exception as e:
                self.print(f"\n✗ Error: {str(e)}", style="red")

    def single_query_mode(self, query: str):
        """Run a single query and exit."""
        if not self.initialize_ai():
            return

        self.print(f"\nQuery: {query}", style="cyan")
        self.print("\nResponse:", style="green")

        try:
            response = self.ai.chat(query)
            self.print_markdown(response)
        except Exception as e:
            self.print(f"✗ Error: {str(e)}", style="red")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Smart AI Assistant - A flexible AI with memory and tools"
    )
    parser.add_argument(
        '--query', '-q',
        type=str,
        help='Single query to run (non-interactive mode)'
    )
    parser.add_argument(
        '--provider', '-p',
        type=str,
        choices=['openai', 'anthropic'],
        help='AI provider to use'
    )
    parser.add_argument(
        '--no-tools',
        action='store_true',
        help='Disable tool usage'
    )

    args = parser.parse_args()

    # Create CLI instance
    cli = CLI(
        provider=args.provider,
        enable_tools=not args.no_tools
    )

    # Run in appropriate mode
    if args.query:
        cli.single_query_mode(args.query)
    else:
        cli.interactive_mode()


if __name__ == "__main__":
    main()
