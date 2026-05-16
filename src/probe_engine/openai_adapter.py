"""OpenAI GPT adapter for the probe engine."""

import os
from typing import List, Dict, Any, Optional
from .base import ProviderAdapter, LLMResponse


class OpenAIAdapter(ProviderAdapter):
    """Adapter for OpenAI GPT models (gpt-4, gpt-3.5-turbo, etc.)."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4", **kwargs):
        super().__init__(api_key, model, **kwargs)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4")
        self.base_url = kwargs.get("base_url", "https://api.openai.com/v1")
        self._client = None

    def _get_client(self):
        """Lazy-load OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            except ImportError:
                raise ImportError(
                    "OpenAI Python package not installed. "
                    "Install with: pip install openai"
                )
        return self._client

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """Send chat request to OpenAI API."""
        client = self._get_client()

        # Merge kwargs with instance config
        request_kwargs = {
            "model": kwargs.pop("model", self.model),
            "messages": messages,
        }
        request_kwargs.update(kwargs)

        try:
            response = client.chat.completions.create(**request_kwargs)

            return LLMResponse(
                content=response.choices[0].message.content or "",
                usage={
                    "prompt_tokens": response.usage.prompt_tokens if hasattr(response.usage, "prompt_tokens") else 0,
                    "completion_tokens": response.usage.completion_tokens if hasattr(response.usage, "completion_tokens") else 0,
                    "total_tokens": response.usage.total_tokens,
                },
                model=response.model,
                raw_response=response.model_dump() if hasattr(response, "model_dump") else None,
            )
        except Exception as e:
            raise RuntimeError(f"OpenAI API error: {e}")

    def get_model_name(self) -> str:
        """Return the model name."""
        return self.model