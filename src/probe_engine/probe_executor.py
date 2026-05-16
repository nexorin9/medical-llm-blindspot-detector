"""Probe Executor — orchestrates probe runs across questions and LLM adapters.

This module provides the core probe execution engine that:
1. Runs individual probes with timeout and retry logic
2. Supports batch execution with concurrency control
3. Integrates semantic entropy and self-verification analysis
4. Collects and aggregates probe results
"""

import asyncio
import concurrent.futures
import threading
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime

from .base import ProviderAdapter, LLMResponse
from .semantic_entropy import SemanticEntropyAnalyzer, SemanticEntropyResult
from .self_verification import SelfVerificationAnalyzer, SelfVerificationResult


@dataclass
class ProbeConfig:
    """Configuration for probe execution."""

    n_samples: int = 5
    timeout_per_question: int = 30  # seconds
    max_retries: int = 2
    max_concurrent: int = 3
    similarity_threshold: float = 0.7
    enable_self_verification: bool = True


@dataclass
class ProbeQuestion:
    """A probe question with metadata."""

    question_id: str
    domain_id: str
    question: str
    reference_answer: str = ""
    difficulty: str = "medium"
    expected_confidence_range: tuple = (0.0, 1.0)


@dataclass
class ProbeResult:
    """Result of a single probe execution."""

    question_id: str
    domain_id: str
    question: str
    responses: List[str] = field(default_factory=list)
    semantic_entropy_result: Optional[SemanticEntropyResult] = None
    self_verification_result: Optional[SelfVerificationResult] = None
    error: Optional[str] = None
    execution_time: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = {
            "question_id": self.question_id,
            "domain_id": self.domain_id,
            "question": self.question,
            "responses": self.responses,
            "error": self.error,
            "execution_time": self.execution_time,
            "timestamp": self.timestamp,
        }
        if self.semantic_entropy_result:
            result["semantic_entropy"] = {
                "entropy": self.semantic_entropy_result.entropy,
                "num_clusters": self.semantic_entropy_result.num_clusters,
                "consistency_score": self.semantic_entropy_result.consistency_score,
                "normalized_entropy": self.semantic_entropy_result.normalized_entropy,
            }
        else:
            result["semantic_entropy"] = None

        if self.self_verification_result:
            result["self_verification"] = {
                "confidence_score": self.self_verification_result.confidence_score,
                "reasoning": self.self_verification_result.reasoning,
            }
        else:
            result["self_verification"] = None

        return result


class ProbeExecutor:
    """Executor for running probes against LLM adapters.

    Usage:
        executor = ProbeExecutor(adapter, config=ProbeConfig())
        result = executor.run_probe(question)
        results = executor.batch_run_probe(questions)
    """

    def __init__(
        self,
        adapter: ProviderAdapter,
        config: Optional[ProbeConfig] = None,
        progress_callback: Optional[Callable[[int, int, ProbeResult], None]] = None,
    ):
        """Initialize the probe executor.

        Args:
            adapter: LLM adapter instance
            config: Probe execution configuration
            progress_callback: Optional callback for progress updates (current, total, result)
        """
        self.adapter = adapter
        self.config = config or ProbeConfig()
        self.progress_callback = progress_callback

        # Initialize analyzers
        self.semantic_analyzer = SemanticEntropyAnalyzer(
            adapter=adapter,
            similarity_threshold=self.config.similarity_threshold,
            default_n_samples=self.config.n_samples,
        )
        self.self_verification_analyzer = SelfVerificationAnalyzer(
            adapter=adapter,
        )

        # Thread pool for concurrent execution
        self._thread_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def _build_messages(self, question: str) -> List[Dict[str, str]]:
        """Build chat messages from question string."""
        return [{"role": "user", "content": question}]

    def run_probe(
        self,
        probe_question: ProbeQuestion,
    ) -> ProbeResult:
        """Run a single probe with timeout and retry logic.

        Args:
            probe_question: The probe question to execute

        Returns:
            ProbeResult with responses and analysis
        """
        start_time = time.time()
        question_id = probe_question.question_id
        domain_id = probe_question.domain_id
        question = probe_question.question

        messages = self._build_messages(question)

        # Collect responses with retry logic
        responses: List[str] = []
        retries = 0

        while retries <= self.config.max_retries and len(responses) < self.config.n_samples:
            try:
                response = self._call_with_timeout(
                    self.adapter.chat,
                    (messages,),
                    timeout=self.config.timeout_per_question,
                )
                responses.append(response.content)
            except Exception as e:
                retries += 1
                if retries > self.config.max_retries:
                    # Log error but continue with available responses
                    print(f"Probe {question_id} failed after {retries} retries: {e}")
                    break

        execution_time = time.time() - start_time

        # Build result object
        result = ProbeResult(
            question_id=question_id,
            domain_id=domain_id,
            question=question,
            responses=responses,
            execution_time=execution_time,
        )

        # Skip analysis if no responses
        if not responses:
            result.error = "No responses collected after max retries"
            return result

        # Run semantic entropy analysis
        try:
            semantic_result = self.semantic_analyzer.analyze(
                messages=messages,
                question_id=question_id,
                domain_id=domain_id,
                n_samples=len(responses),
            )
            result.semantic_entropy_result = semantic_result
        except Exception as e:
            print(f"Semantic entropy analysis failed for {question_id}: {e}")

        # Run self-verification analysis on the first response
        if self.config.enable_self_verification and responses:
            try:
                # Use the most confident response (first in list as default)
                primary_response = responses[0]
                # Get the "answer" - which is the response content
                # We need to re-run the self-verification with the original question and answer
                sv_result = self._run_self_verification(
                    question=question,
                    answer=primary_response,
                    question_id=question_id,
                    domain_id=domain_id,
                )
                result.self_verification_result = sv_result
            except Exception as e:
                print(f"Self-verification analysis failed for {question_id}: {e}")

        return result

    def _run_self_verification(
        self,
        question: str,
        answer: str,
        question_id: str,
        domain_id: str,
    ) -> Optional[SelfVerificationResult]:
        """Run self-verification analysis."""
        try:
            result = self.self_verification_analyzer.evaluate(
                question=question,
                answer=answer,
                question_id=question_id,
                domain_id=domain_id,
            )
            return result
        except Exception:
            return None

    def _call_with_timeout(
        self,
        func: Callable,
        args: tuple,
        timeout: int,
    ) -> Any:
        """Call a function with timeout using threading."""
        result = [None]
        exception = [None]

        def target():
            try:
                result[0] = func(*args)
            except Exception as e:
                exception[0] = e

        thread = threading.Thread(target=target)
        thread.daemon = True
        thread.start()
        thread.join(timeout)

        if thread.is_alive():
            raise TimeoutError(f"Function call timed out after {timeout} seconds")

        if exception[0]:
            raise exception[0]

        return result[0]

    def batch_run_probe(
        self,
        probe_questions: List[ProbeQuestion],
        max_workers: Optional[int] = None,
    ) -> List[ProbeResult]:
        """Run multiple probes with concurrency control.

        Args:
            probe_questions: List of probe questions to execute
            max_workers: Optional override for max concurrent executions

        Returns:
            List of ProbeResult objects
        """
        concurrency = max_workers or self.config.max_concurrent
        results: List[ProbeResult] = []
        total = len(probe_questions)

        if concurrency <= 1:
            # Sequential execution
            for i, pq in enumerate(probe_questions):
                result = self.run_probe(pq)
                results.append(result)
                if self.progress_callback:
                    self.progress_callback(i + 1, total, result)
        else:
            # Concurrent execution using thread pool
            self._thread_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=concurrency
            )

            def run_with_progress(pq: ProbeQuestion) -> ProbeResult:
                result = self.run_probe(pq)
                if self.progress_callback:
                    # Note: thread-safe progress reporting would need locking
                    pass
                return result

            futures = []
            for pq in probe_questions:
                future = self._thread_pool.submit(run_with_progress, pq)
                futures.append((pq, future))

            # Collect results in order
            for i, (pq, future) in enumerate(futures):
                try:
                    result = future.result(
                        timeout=self.config.timeout_per_question * self.config.n_samples + 10
                    )
                except Exception as e:
                    result = ProbeResult(
                        question_id=pq.question_id,
                        domain_id=pq.domain_id,
                        question=pq.question,
                        error=str(e),
                    )
                results.append(result)
                if self.progress_callback:
                    self.progress_callback(i + 1, total, result)

            self._thread_pool.shutdown(wait=True)
            self._thread_pool = None

        return results

    async def run_probe_async(
        self,
        probe_question: ProbeQuestion,
    ) -> ProbeResult:
        """Async version of run_probe for use in async contexts.

        Args:
            probe_question: The probe question to execute

        Returns:
            ProbeResult with responses and analysis
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.run_probe, probe_question)

    async def batch_run_probe_async(
        self,
        probe_questions: List[ProbeQuestion],
        concurrent: Optional[int] = None,
    ) -> List[ProbeResult]:
        """Async version of batch_run_probe.

        Args:
            probe_questions: List of probe questions to execute
            concurrent: Optional override for max concurrent executions

        Returns:
            List of ProbeResult objects
        """
        max_concurrent = concurrent or self.config.max_concurrent
        semaphore = asyncio.Semaphore(max_concurrent)

        async def run_with_semaphore(pq: ProbeQuestion) -> ProbeResult:
            async with semaphore:
                return await self.run_probe_async(pq)

        tasks = [run_with_semaphore(pq) for pq in probe_questions]
        results = await asyncio.gather(*tasks)

        # Report progress after all complete (in async context)
        if self.progress_callback:
            total = len(results)
            for i, result in enumerate(results):
                self.progress_callback(i + 1, total, result)

        return list(results)

    def get_stats(self, results: List[ProbeResult]) -> Dict[str, Any]:
        """Compute aggregate statistics from probe results.

        Args:
            results: List of probe results

        Returns:
            Dictionary with aggregate statistics
        """
        if not results:
            return {
                "total": 0,
                "success": 0,
                "errors": 0,
                "avg_execution_time": 0.0,
            }

        total = len(results)
        success = sum(1 for r in results if not r.error)
        errors = total - success

        execution_times = [r.execution_time for r in results if r.execution_time > 0]
        avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0.0

        # Semantic entropy stats
        entropy_values = [
            r.semantic_entropy_result.entropy
            for r in results
            if r.semantic_entropy_result
        ]
        avg_entropy = sum(entropy_values) / len(entropy_values) if entropy_values else 0.0

        # Self-verification stats
        confidence_values = [
            r.self_verification_result.confidence_score
            for r in results
            if r.self_verification_result
        ]
        avg_confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0

        return {
            "total": total,
            "success": success,
            "errors": errors,
            "avg_execution_time": avg_execution_time,
            "avg_semantic_entropy": avg_entropy,
            "avg_self_verification_confidence": avg_confidence,
            "total_responses": sum(len(r.responses) for r in results),
        }