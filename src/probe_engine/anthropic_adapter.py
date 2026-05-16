"""Anthropic Claude adapter for the probe engine."""

import os
from typing import List, Dict, Any, Optional
from .base import ProviderAdapter, LLMResponse


class AnthropicAdapter(ProviderAdapter):
    """Adapter for Anthropic Claude models (claude-3-opus, claude-3-sonnet, etc.)."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-sonnet-20240229", **kwargs):
        super().__init__(api_key, model, **kwargs)
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-3-sonnet-20240229")
        self.base_url = kwargs.get("base_url", "https://api.anthropic.com/v1")
        self._client = None

    def _get_client(self):
        """Lazy-load Anthropic client."""
        if self._client is None:
            try:
                from anthropic import Anthropic
                self._client = Anthropic(api_key=self.api_key, base_url=self.base_url)
            except ImportError:
                raise ImportError(
                    "Anthropic Python package not installed. "
                    "Install with: pip install anthropic"
                )
        return self._client

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """Send chat request to Anthropic API."""
        client = self._get_client()

        # Convert messages to Anthropic format
        anthropic_messages = []
        for msg in messages:
            anthropic_messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

        request_kwargs = {
            "model": kwargs.pop("model", self.model),
            "messages": anthropic_messages,
        }
        request_kwargs.update(kwargs)

        try:
            response = client.messages.create(**request_kwargs)

            return LLMResponse(
                content=response.content[0].text if hasattr(response.content[0], "text") else str(response.content[0]),
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
                model=response.model,
                raw_response=response.model_dump() if hasattr(response, "model_dump") else None,
            )
        except Exception as e:
            raise RuntimeError(f"Anthropic API error: {e}")

    def get_model_name(self) -> str:
        """Return the model name."""
        return self.model