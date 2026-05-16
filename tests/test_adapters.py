"""Unit tests for LLM provider adapters."""

import pytest
from probe_engine import (
    ProviderAdapter,
    OpenAIAdapter,
    AnthropicAdapter,
    MockAdapter,
    create_adapter,
    list_available_providers,
)
from probe_engine.base import LLMResponse


class TestMockAdapter:
    """Tests for MockAdapter."""

    def test_mock_adapter_initialization(self):
        """Test MockAdapter can be initialized."""
        adapter = MockAdapter()
        assert adapter.model == "mock-local"
        assert adapter.get_model_name() == "mock-local"

    def test_mock_adapter_with_custom_model(self):
        """Test MockAdapter with custom model name."""
        adapter = MockAdapter(model="custom-model")
        assert adapter.model == "custom-model"

    def test_mock_adapter_chat(self):
        """Test MockAdapter chat returns valid response."""
        adapter = MockAdapter()
        messages = [{"role": "user", "content": "What is the treatment for hypertension?"}]
        response = adapter.chat(messages)

        assert isinstance(response, LLMResponse)
        assert isinstance(response.content, str)
        assert len(response.content) > 0
        assert response.model == "mock-local"
        assert "prompt_tokens" in response.usage
        assert "completion_tokens" in response.usage
        assert "total_tokens" in response.usage

    def test_mock_adapter_medical_keyword(self):
        """Test MockAdapter responds to medical keywords."""
        adapter = MockAdapter(seed=123)
        messages = [{"role": "user", "content": "What are the medical considerations?"}]
        response = adapter.chat(messages)
        assert "medical" in response.content.lower() or "clinical" in response.content.lower()

    def test_mock_adapter_deterministic(self):
        """Test MockAdapter produces deterministic responses with same seed."""
        adapter1 = MockAdapter(seed=42)
        adapter2 = MockAdapter(seed=42)

        messages = [{"role": "user", "content": "test input"}]

        response1 = adapter1.chat(messages)
        response2 = adapter2.chat(messages)

        assert response1.content == response2.content


class TestFactory:
    """Tests for adapter factory."""

    def test_create_mock_adapter(self):
        """Test creating mock adapter explicitly."""
        adapter = create_adapter(provider="mock")
        assert isinstance(adapter, MockAdapter)

    def test_create_mock_adapter_no_key(self):
        """Test auto-fallback to mock when no API key available."""
        adapter = create_adapter()
        assert isinstance(adapter, MockAdapter)

    def test_list_available_providers(self):
        """Test listing available providers."""
        providers = list_available_providers()
        assert "mock" in providers
        assert providers["mock"] is True


class TestLLMResponse:
    """Tests for LLMResponse dataclass."""

    def test_llm_response_creation(self):
        """Test LLMResponse dataclass works correctly."""
        response = LLMResponse(
            content="Test response",
            usage={"prompt_tokens": 10, "completion_tokens": 20},
            model="test-model",
        )
        assert response.content == "Test response"
        assert response.usage["prompt_tokens"] == 10
        assert response.model == "test-model"
        assert response.raw_response is None


class TestProviderAdapterInterface:
    """Tests that all adapters implement the expected interface."""

    def test_mock_adapter_interface(self):
        """Test MockAdapter has required methods."""
        adapter = MockAdapter()
        assert hasattr(adapter, "chat")
        assert hasattr(adapter, "get_model_name")
        assert callable(adapter.chat)
        assert callable(adapter.get_model_name)

    def test_openai_adapter_interface(self):
        """Test OpenAIAdapter has required methods."""
        adapter = OpenAIAdapter(api_key="test-key")
        assert hasattr(adapter, "chat")
        assert hasattr(adapter, "get_model_name")
        assert callable(adapter.chat)
        assert callable(adapter.get_model_name)

    def test_anthropic_adapter_interface(self):
        """Test AnthropicAdapter has required methods."""
        adapter = AnthropicAdapter(api_key="test-key")
        assert hasattr(adapter, "chat")
        assert hasattr(adapter, "get_model_name")
        assert callable(adapter.chat)
        assert callable(adapter.get_model_name)