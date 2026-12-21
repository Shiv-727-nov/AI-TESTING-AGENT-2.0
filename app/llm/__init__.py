"""LLM provider abstraction.

Importing this package pulls in no vendor SDK; see `app.llm.base`.

`AnthropicProvider`, `GeminiProvider`, `OpenRouterProvider` and `get_provider`
are resolved on first attribute access (PEP 562), the same way `app.ingestion`
defers its DB-aware service. That is what keeps `import app.llm` free of the
Anthropic, Google GenAI and OpenAI packages — tests assert it.
"""

from typing import TYPE_CHECKING, Any

from app.llm.base import LLMProvider, LLMResult, LLMUsage, SchemaT

if TYPE_CHECKING:
    from app.llm.anthropic import AnthropicProvider
    from app.llm.factory import get_provider
    from app.llm.gemini import GeminiProvider
    from app.llm.openrouter import OpenRouterProvider

_LAZY = {
    "AnthropicProvider": "app.llm.anthropic",
    "GeminiProvider": "app.llm.gemini",
    "OpenRouterProvider": "app.llm.openrouter",
    "get_provider": "app.llm.factory",
}

__all__ = [
    "AnthropicProvider",
    "GeminiProvider",
    "LLMProvider",
    "LLMResult",
    "LLMUsage",
    "OpenRouterProvider",
    "SchemaT",
    "get_provider",
]


def __getattr__(name: str) -> Any:
    """Import the provider and factory on first use (PEP 562)."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    return getattr(import_module(module_name), name)
