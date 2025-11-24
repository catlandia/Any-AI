"""Web search tool implementation."""

import os
import requests
from typing import Any, Dict, List
from .base import BaseTool


class WebSearchTool(BaseTool):
    """Tool for searching the web."""

    def __init__(self, api_key: str = None):
        """Initialize web search tool."""
        self.api_key = api_key or os.getenv('SERPER_API_KEY')

    @property
    def name(self) -> str:
        """Return tool name."""
        return "web_search"

    @property
    def description(self) -> str:
        """Return tool description."""
        return "Search the web for current information. Input should be a search query string."

    def execute(self, query: str, num_results: int = 5) -> Any:
        """
        Execute a web search.

        Args:
            query: Search query string
            num_results: Number of results to return

        Returns:
            Search results
        """
        if not self.api_key:
            return {
                "error": "Web search not configured. Set SERPER_API_KEY in .env",
                "simulated": True,
                "query": query,
                "message": "This is a simulated response. Configure API key for real results."
            }

        try:
            url = "https://google.serper.dev/search"
            headers = {
                'X-API-KEY': self.api_key,
                'Content-Type': 'application/json'
            }
            data = {
                'q': query,
                'num': num_results
            }

            response = requests.post(url, json=data, headers=headers, timeout=10)
            response.raise_for_status()

            results = response.json()
            return self._format_results(results)
        except Exception as e:
            return {
                "error": f"Search failed: {str(e)}",
                "query": query
            }

    def _format_results(self, results: Dict) -> List[Dict[str, str]]:
        """Format search results."""
        formatted = []

        if 'organic' in results:
            for result in results['organic'][:5]:
                formatted.append({
                    'title': result.get('title', ''),
                    'snippet': result.get('snippet', ''),
                    'link': result.get('link', '')
                })

        return formatted
