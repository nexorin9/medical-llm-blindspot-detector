"""Factory for creating LLM provider adapters based on configuration."""

import os
from typing import Optional
from .base import ProviderAdapter
from .openai_adapter import OpenAIAdapter
from .anthropic_adapter import AnthropicAdapter
from .mock_adapter import MockAdapter


def create_adapter(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    **kwargs
) -> ProviderAdapter:
    """
    Create an LLM adapter based on provider type or available API keys.

    Priority:
    1. If provider is explicitly specified, use that provider
    2. If OPENAI_API_KEY is available, use OpenAI
    3. If ANTHROPIC_API_KEY is available, use Anthropic
    4. Fall back to MockAdapter for local development/testing

    Args:
        provider: One of "openai", "anthropic", "mock", or None for auto-detection
        api_key: Optional API key override
        model: Optional model name override
        **kwargs: Additional provider-specific arguments

    Returns:
        An initialized ProviderAdapter instance
    """
    # Explicit provider selection
    if provider:
        provider = provider.lower()
        if provider == "openai":
            return OpenAIAdapter(api_key=api_key, model=model, **kwargs)
        elif provider == "anthropic":
            return AnthropicAdapter(api_key=api_key, model=model, **kwargs)
        elif provider == "mock":
            return MockAdapter(api_key=api_key, model=model or "mock-local", **kwargs)
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'openai', 'anthropic', or 'mock'.")

    # Auto-detection based on available API keys
    openai_key = api_key or os.getenv("OPENAI_API_KEY")
    anthropic_key = api_key or os.getenv("ANTHROPIC_API_KEY")

    if openai_key:
        return OpenAIAdapter(api_key=openai_key, model=model, **kwargs)
    elif anthropic_key:
        return AnthropicAdapter(api_key=anthropic_key, model=model, **kwargs)
    else:
        # Fall back to mock adapter
        return MockAdapter(api_key=api_key, model=model or "mock-local", **kwargs)


def list_available_providers() -> dict:
    """Check which API providers have available credentials."""
    return {
        "openai": bool(os.getenv("OPENAI_API_KEY")),
        "anthropic": bool(os.getenv("ANTHROPIC_API_KEY")),
        "mock": True,  # Mock is always available
    }