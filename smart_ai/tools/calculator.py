"""Calculator tool implementation."""

from typing import Any
from .base import BaseTool


class CalculatorTool(BaseTool):
    """Tool for performing calculations."""

    @property
    def name(self) -> str:
        """Return tool name."""
        return "calculator"

    @property
    def description(self) -> str:
        """Return tool description."""
        return "Perform mathematical calculations. Input should be a mathematical expression."

    def execute(self, expression: str) -> Any:
        """
        Execute a calculation.

        Args:
            expression: Mathematical expression to evaluate

        Returns:
            Calculation result
        """
        try:
            # Safe evaluation of mathematical expressions
            # Remove any potentially dangerous characters
            safe_expr = expression.replace('^', '**')

            # Only allow basic math operations
            allowed_chars = set('0123456789+-*/()., ')
            if not all(c in allowed_chars or c.isdigit() for c in safe_expr):
                return {
                    "error": "Invalid characters in expression",
                    "expression": expression
                }

            result = eval(safe_expr, {"__builtins__": {}}, {})
            return {
                "expression": expression,
                "result": result
            }
        except Exception as e:
            return {
                "error": f"Calculation failed: {str(e)}",
                "expression": expression
            }
