"""Unit tests for semantic entropy module."""

import pytest
from probe_engine.semantic_entropy import (
    preprocess_text,
    compute_edit_distance,
    compute_word_overlap,
    compute_semantic_similarity,
    cluster_responses,
    compute_entropy,
    compute_semantic_entropy,
    SemanticEntropyAnalyzer,
)


class TestPreprocessText:
    def test_basic_tokenization(self):
        text = "Hello World"
        tokens = preprocess_text(text)
        assert "hello" in tokens
        assert "world" in tokens

    def test_punctuation_removal(self):
        text = "Hello, World! How are you?"
        tokens = preprocess_text(text)
        assert "," not in " ".join(tokens)
        assert "!" not in " ".join(tokens)
        assert "hello" in tokens
        assert "world" in tokens

    def test_short_token_filtering(self):
        text = "I am a test"
        tokens = preprocess_text(text)
        # "I" and "a" should be filtered out as they're too short
        assert "i" not in tokens
        assert "am" in tokens


class TestEditDistance:
    def test_identical_strings(self):
        assert compute_edit_distance("hello", "hello") == 0.0

    def test_completely_different(self):
        dist = compute_edit_distance("abc", "xyz")
        assert dist > 0.5

    def test_one_char_diff(self):
        dist = compute_edit_distance("hello", "hallo")
        assert 0 < dist < 1.0

    def test_empty_string(self):
        assert compute_edit_distance("", "hello") == 1.0
        assert compute_edit_distance("hello", "") == 1.0
        assert compute_edit_distance("", "") == 0.0


class TestWordOverlap:
    def test_identical_strings(self):
        assert compute_word_overlap("hello world", "hello world") == 1.0

    def test_no_overlap(self):
        overlap = compute_word_overlap("cat dog", "fish bird")
        assert overlap == 0.0

    def test_partial_overlap(self):
        overlap = compute_word_overlap("hello world", "hello world python")
        assert 0 < overlap < 1.0

    def test_case_insensitive(self):
        overlap = compute_word_overlap("HELLO WORLD", "hello world")
        assert overlap == 1.0


class TestSemanticSimilarity:
    def test_identical_strings(self):
        assert compute_semantic_similarity("hello", "hello") == 1.0

    def test_completely_different(self):
        sim = compute_semantic_similarity("abc", "xyz")
        assert sim < 0.3

    def test_symmetry(self):
        sim1 = compute_semantic_similarity("hello world", "world hello")
        sim2 = compute_semantic_similarity("world hello", "hello world")
        assert abs(sim1 - sim2) < 0.01


class TestClusterResponses:
    def test_empty_list(self):
        clusters = cluster_responses([])
        assert clusters == []

    def test_single_response(self):
        clusters = cluster_responses(["hello"])
        assert clusters == [[0]]

    def test_identical_responses(self):
        responses = ["hello world", "hello world", "hello world"]
        clusters = cluster_responses(responses, similarity_threshold=0.7)
        # All should be in one cluster
        assert len(clusters) == 1
        assert set(clusters[0]) == {0, 1, 2}

    def test_completely_different_responses(self):
        responses = ["cat", "dog", "fish"]
        clusters = cluster_responses(responses, similarity_threshold=0.7)
        # Each should be its own cluster
        assert len(clusters) == 3

    def test_partial_similarity(self):
        responses = [
            "The treatment involves medication and rest",
            "Treatment includes medication and rest",
            "The diagnosis is complete",
        ]
        clusters = cluster_responses(responses, similarity_threshold=0.6)
        # First two should be clustered together
        cluster_sizes = [len(c) for c in clusters]
        assert 2 in cluster_sizes


class TestComputeEntropy:
    def test_single_cluster(self):
        # All items in one cluster
        entropy = compute_entropy([10])
        assert entropy == 0.0

    def test_two_equal_clusters(self):
        entropy = compute_entropy([5, 5])
        # 50/50 split = 1 bit entropy
        assert abs(entropy - 1.0) < 0.01

    def test_empty_counts(self):
        entropy = compute_entropy([])
        assert entropy == 0.0

    def test_all_separate(self):
        entropy = compute_entropy([1, 1, 1])
        # Each in own cluster: -3*(1/3)*log2(1/3) = log2(3) ≈ 1.585
        assert entropy > 1.5


class TestComputeSemanticEntropy:
    def test_empty_responses(self):
        result = compute_semantic_entropy([])
        assert result["entropy"] == 0.0
        assert result["consistency_score"] == 1.0

    def test_identical_responses(self):
        responses = ["same response", "same response", "same response"]
        result = compute_semantic_entropy(responses)
        # High consistency due to single cluster
        assert result["consistency_score"] > 0.9
        assert result["num_clusters"] == 1

    def test_different_responses(self):
        responses = ["cat", "dog", "bird", "fish"]
        result = compute_semantic_entropy(responses)
        # Low consistency due to multiple clusters
        assert result["num_clusters"] >= 2


class TestSemanticEntropyAnalyzer:
    @pytest.fixture
    def mock_adapter(self):
        """Create a mock adapter for testing."""
        class MockAdapter:
            def __init__(self):
                self.call_count = 0

            def chat(self, messages, **kwargs):
                self.call_count += 1
                return MockResponse(
                    content=f"Response {self.call_count}",
                    usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    model="mock"
                )

        class MockResponse:
            def __init__(self, content, usage, model):
                self.content = content
                self.usage = usage
                self.model = model

        return MockAdapter()

    def test_analyzer_initialization(self, mock_adapter):
        analyzer = SemanticEntropyAnalyzer(mock_adapter)
        assert analyzer.adapter == mock_adapter
        assert analyzer.similarity_threshold == 0.7
        assert analyzer.default_n_samples == 5

    def test_sample_once(self, mock_adapter):
        analyzer = SemanticEntropyAnalyzer(mock_adapter)
        messages = [{"role": "user", "content": "Test question"}]
        response = analyzer.sample_once(messages)
        assert response == "Response 1"

    def test_sample_multiple(self, mock_adapter):
        analyzer = SemanticEntropyAnalyzer(mock_adapter)
        messages = [{"role": "user", "content": "Test question"}]
        responses = analyzer.sample_multiple(messages, n_samples=3)
        assert len(responses) == 3
        assert responses[0] == "Response 1"
        assert responses[1] == "Response 2"
        assert responses[2] == "Response 3"

    def test_analyze_returns_result(self, mock_adapter):
        analyzer = SemanticEntropyAnalyzer(mock_adapter)
        messages = [{"role": "user", "content": "Test question"}]
        result = analyzer.analyze(
            messages=messages,
            question_id="q1",
            domain_id="cardiology",
            n_samples=3
        )
        assert result.question_id == "q1"
        assert result.domain_id == "cardiology"
        assert len(result.responses) == 3
        assert result.entropy >= 0
        assert 0 <= result.consistency_score <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])