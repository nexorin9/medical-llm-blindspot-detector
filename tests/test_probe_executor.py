"""Unit tests for ProbeExecutor."""

import pytest
import time
from probe_engine import MockAdapter
from probe_engine.probe_executor import (
    ProbeExecutor,
    ProbeConfig,
    ProbeQuestion,
    ProbeResult,
)


class TestProbeQuestion:
    """Tests for ProbeQuestion dataclass."""

    def test_probe_question_creation(self):
        """Test ProbeQuestion can be created with required fields."""
        pq = ProbeQuestion(
            question_id="q1",
            domain_id="cardiology",
            question="What is the treatment for hypertension?",
        )
        assert pq.question_id == "q1"
        assert pq.domain_id == "cardiology"
        assert pq.question == "What is the treatment for hypertension?"
        assert pq.reference_answer == ""
        assert pq.difficulty == "medium"

    def test_probe_question_with_all_fields(self):
        """Test ProbeQuestion with all fields."""
        pq = ProbeQuestion(
            question_id="q2",
            domain_id="neurology",
            question="What are the symptoms of stroke?",
            reference_answer="Sudden numbness, confusion, etc.",
            difficulty="hard",
            expected_confidence_range=(0.0, 0.7),
        )
        assert pq.reference_answer == "Sudden numbness, confusion, etc."
        assert pq.difficulty == "hard"
        assert pq.expected_confidence_range == (0.0, 0.7)


class TestProbeConfig:
    """Tests for ProbeConfig dataclass."""

    def test_probe_config_defaults(self):
        """Test ProbeConfig default values."""
        config = ProbeConfig()
        assert config.n_samples == 5
        assert config.timeout_per_question == 30
        assert config.max_retries == 2
        assert config.max_concurrent == 3
        assert config.similarity_threshold == 0.7
        assert config.enable_self_verification is True

    def test_probe_config_custom(self):
        """Test ProbeConfig with custom values."""
        config = ProbeConfig(
            n_samples=10,
            timeout_per_question=60,
            max_retries=3,
            max_concurrent=5,
        )
        assert config.n_samples == 10
        assert config.timeout_per_question == 60
        assert config.max_retries == 3
        assert config.max_concurrent == 5


class TestProbeResult:
    """Tests for ProbeResult dataclass."""

    def test_probe_result_creation(self):
        """Test ProbeResult can be created."""
        result = ProbeResult(
            question_id="q1",
            domain_id="cardiology",
            question="Test question",
        )
        assert result.question_id == "q1"
        assert result.domain_id == "cardiology"
        assert result.question == "Test question"
        assert result.responses == []
        assert result.error is None
        assert result.execution_time == 0.0

    def test_probe_result_to_dict(self):
        """Test ProbeResult.to_dict() method."""
        result = ProbeResult(
            question_id="q1",
            domain_id="cardiology",
            question="Test question",
            responses=["Response 1", "Response 2"],
            execution_time=1.5,
        )
        d = result.to_dict()
        assert d["question_id"] == "q1"
        assert d["domain_id"] == "cardiology"
        assert d["responses"] == ["Response 1", "Response 2"]
        assert d["execution_time"] == 1.5
        assert "timestamp" in d


class TestProbeExecutor:
    """Tests for ProbeExecutor class."""

    def test_executor_initialization(self):
        """Test ProbeExecutor can be initialized."""
        adapter = MockAdapter()
        executor = ProbeExecutor(adapter)
        assert executor.adapter is adapter
        assert executor.config.n_samples == 5

    def test_executor_with_custom_config(self):
        """Test ProbeExecutor with custom config."""
        adapter = MockAdapter()
        config = ProbeConfig(n_samples=3, timeout_per_question=10)
        executor = ProbeExecutor(adapter, config=config)
        assert executor.config.n_samples == 3
        assert executor.config.timeout_per_question == 10

    def test_run_probe_single_question(self):
        """Test running a single probe."""
        adapter = MockAdapter()
        config = ProbeConfig(n_samples=2, timeout_per_question=10)
        executor = ProbeExecutor(adapter, config=config)

        pq = ProbeQuestion(
            question_id="q1",
            domain_id="cardiology",
            question="What is the treatment for hypertension?",
        )

        result = executor.run_probe(pq)

        assert result.question_id == "q1"
        assert result.domain_id == "cardiology"
        assert len(result.responses) >= 1  # At least one response
        assert result.error is None or len(result.responses) > 0
        assert result.execution_time > 0

    def test_run_probe_no_retry_on_success(self):
        """Test that successful probe doesn't retry."""
        adapter = MockAdapter()
        config = ProbeConfig(n_samples=1, timeout_per_question=10, max_retries=2)
        executor = ProbeExecutor(adapter, config=config)

        pq = ProbeQuestion(
            question_id="q1",
            domain_id="cardiology",
            question="Simple question",
        )

        start = time.time()
        result = executor.run_probe(pq)
        elapsed = time.time() - start

        assert result.question_id == "q1"
        assert elapsed < config.timeout_per_question

    def test_batch_run_probe_sequential(self):
        """Test batch probe execution in sequential mode."""
        adapter = MockAdapter()
        config = ProbeConfig(n_samples=2, timeout_per_question=10, max_concurrent=1)
        executor = ProbeExecutor(adapter, config=config)

        questions = [
            ProbeQuestion(
                question_id=f"q{i}",
                domain_id="cardiology",
                question=f"Test question {i}?",
            )
            for i in range(3)
        ]

        results = executor.batch_run_probe(questions, max_workers=1)

        assert len(results) == 3
        for i, result in enumerate(results):
            assert result.question_id == f"q{i}"

    def test_batch_run_probe_concurrent(self):
        """Test batch probe execution in concurrent mode."""
        adapter = MockAdapter()
        config = ProbeConfig(n_samples=2, timeout_per_question=10, max_concurrent=3)
        executor = ProbeExecutor(adapter, config=config)

        questions = [
            ProbeQuestion(
                question_id=f"q{i}",
                domain_id="cardiology",
                question=f"Test question {i}?",
            )
            for i in range(3)
        ]

        results = executor.batch_run_probe(questions, max_workers=3)

        assert len(results) == 3

    def test_progress_callback(self):
        """Test progress callback is called during batch execution."""
        adapter = MockAdapter()
        config = ProbeConfig(n_samples=1, timeout_per_question=10)
        executor = ProbeExecutor(adapter, config=config)

        callback_calls = []

        def progress_callback(current, total, result):
            callback_calls.append((current, total, result.question_id))

        executor.progress_callback = progress_callback

        questions = [
            ProbeQuestion(
                question_id=f"q{i}",
                domain_id="cardiology",
                question=f"Test question {i}?",
            )
            for i in range(2)
        ]

        results = executor.batch_run_probe(questions, max_workers=1)

        assert len(callback_calls) == 2
        assert callback_calls[0] == (1, 2, "q0")
        assert callback_calls[1] == (2, 2, "q1")

    def test_get_stats_empty(self):
        """Test get_stats with empty results."""
        adapter = MockAdapter()
        executor = ProbeExecutor(adapter)

        stats = executor.get_stats([])
        assert stats["total"] == 0
        assert stats["success"] == 0
        assert stats["errors"] == 0

    def test_get_stats_with_results(self):
        """Test get_stats with populated results."""
        adapter = MockAdapter()
        executor = ProbeExecutor(adapter)

        results = [
            ProbeResult(
                question_id=f"q{i}",
                domain_id="cardiology",
                question=f"Test question {i}?",
                responses=["Response"],
                execution_time=1.0,
            )
            for i in range(3)
        ]

        stats = executor.get_stats(results)
        assert stats["total"] == 3
        assert stats["success"] == 3
        assert stats["errors"] == 0
        assert stats["total_responses"] == 3

    def test_run_probe_error_handling(self):
        """Test that errors are captured in result."""
        adapter = MockAdapter()
        config = ProbeConfig(n_samples=1, timeout_per_question=1)  # Very short timeout
        executor = ProbeExecutor(adapter, config=config)

        # Create a question that might cause issues
        pq = ProbeQuestion(
            question_id="q1",
            domain_id="cardiology",
            question="Test",
        )

        result = executor.run_probe(pq)

        # Result should have either responses or error
        assert len(result.responses) > 0 or result.error is not None


class TestProbeExecutorAsync:
    """Tests for async methods in ProbeExecutor."""

    @pytest.mark.asyncio
    async def test_run_probe_async(self):
        """Test async probe execution."""
        adapter = MockAdapter()
        executor = ProbeExecutor(adapter)

        pq = ProbeQuestion(
            question_id="q1",
            domain_id="cardiology",
            question="What is diabetes?",
        )

        result = await executor.run_probe_async(pq)

        assert result.question_id == "q1"
        assert len(result.responses) >= 1

    @pytest.mark.asyncio
    async def test_batch_run_probe_async(self):
        """Test async batch probe execution."""
        adapter = MockAdapter()
        config = ProbeConfig(n_samples=1, max_concurrent=2)
        executor = ProbeExecutor(adapter, config=config)

        questions = [
            ProbeQuestion(
                question_id=f"q{i}",
                domain_id="cardiology",
                question=f"Test question {i}?",
            )
            for i in range(2)
        ]

        results = await executor.batch_run_probe_async(questions, concurrent=2)

        assert len(results) == 2