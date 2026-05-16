"""Base class for LLM provider adapters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional


@dataclass
class LLMResponse:
    """Standardized response from LLM providers."""

    content: str
    usage: Dict[str, int]
    model: str
    raw_response: Optional[Dict[str, Any]] = None


class ProviderAdapter(ABC):
    """Abstract base class for LLM provider adapters."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, **kwargs):
        self.api_key = api_key
        self.model = model
        self.extra_kwargs = kwargs

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """
        Send a chat request to the LLM provider.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
                     Example: [{"role": "user", "content": "Hello"}]
            **kwargs: Additional provider-specific parameters.

        Returns:
            LLMResponse with content, usage, model, and raw_response.
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model name being used."""
        pass

    def supportsstreaming(self) -> bool:
        """Return whether this adapter supports streaming responses."""
        return False