"""Tests for self_verification module."""

import pytest
from probe_engine.self_verification import (
    SelfVerificationAnalyzer,
    SelfVerificationResult,
    build_self_eval_prompt,
    parse_confidence_score,
    FEW_SHOT_EXAMPLES,
)
from probe_engine.mock_adapter import MockAdapter


class TestParseConfidenceScore:
    """Tests for parse_confidence_score function."""

    def test_parse_valid_score_0_85(self):
        """Test parsing a valid confidence score of 0.85."""
        response = "CONFIDENCE: 0.85\nREASONING: This is a standard medical fact."
        score, reasoning = parse_confidence_score(response)
        assert score == 0.85
        assert "standard medical fact" in reasoning.lower()

    def test_parse_valid_score_1_0(self):
        """Test parsing a perfect confidence score of 1.0."""
        response = "CONFIDENCE: 1.0\nREASONING: This is a well-established fact."
        score, reasoning = parse_confidence_score(response)
        assert score == 1.0

    def test_parse_valid_score_0_0(self):
        """Test parsing a zero confidence score."""
        response = "CONFIDENCE: 0.0\nREASONING: I have no confidence in this answer."
        score, reasoning = parse_confidence_score(response)
        assert score == 0.0

    def test_parse_score_without_space(self):
        """Test parsing confidence with no space after colon."""
        response = "CONFIDENCE:0.75\nREASONING: Moderate confidence."
        score, reasoning = parse_confidence_score(response)
        assert score == 0.75

    def test_parse_score_case_insensitive(self):
        """Test parsing confidence is case insensitive."""
        response = "confidence: 0.65\nreasoning: Some reasoning here."
        score, reasoning = parse_confidence_score(response, )
        assert score == 0.65

    def test_parse_score_on_100_scale(self):
        """Test parsing score on 0-100 scale gets normalized."""
        response = "CONFIDENCE: 75\nREASONING: Mid-range confidence."
        score, reasoning = parse_confidence_score(response)
        assert score == 0.75

    def test_parse_score_clamps_high_values(self):
        """Test that scores > 1 are clamped to 1.0."""
        response = "CONFIDENCE: 1.5\nREASONING: Very high confidence."
        score, reasoning = parse_confidence_score(response)
        assert score == 1.0

    def test_parse_score_clamps_negative(self):
        """Test that negative scores are clamped to 0.0."""
        response = "CONFIDENCE: -0.5\nREASONING: Negative confidence."
        score, reasoning = parse_confidence_score(response)
        assert score == 0.0

    def test_parse_missing_confidence_returns_none(self):
        """Test that missing confidence returns None."""
        response = "REASONING: No confidence score provided."
        score, reasoning = parse_confidence_score(response)
        assert score is None
        assert reasoning is None

    def test_parse_invalid_score_returns_none(self):
        """Test that invalid score format returns None."""
        response = "CONFIDENCE: very high\nREASONING: Should fail."
        score, reasoning = parse_confidence_score(response)
        assert score is None


class TestBuildSelfEvalPrompt:
    """Tests for build_self_eval_prompt function."""

    def test_build_prompt_without_few_shot(self):
        """Test building prompt without few-shot examples."""
        question = "What is the treatment for X?"
        answer = "Treatment involves medication."
        messages = build_self_eval_prompt(question, answer, include_few_shot=False)

        # Should have just system and user message
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert question in messages[1]["content"]
        assert answer in messages[1]["content"]

    def test_build_prompt_with_few_shot(self):
        """Test building prompt with few-shot examples."""
        question = "Test question?"
        answer = "Test answer."
        messages = build_self_eval_prompt(question, answer, include_few_shot=True)

        # Should have: system + 3 user/assistant pairs + final user message
        assert len(messages) == 1 + len(FEW_SHOT_EXAMPLES) * 2 + 1

        # First message should be system
        assert messages[0]["role"] == "system"

        # Check few-shot examples are included
        assert messages[1]["role"] == "user"  # First example question
        assert FEW_SHOT_EXAMPLES[0]["question"] in messages[1]["content"]

    def test_prompt_contains_question_and_answer(self):
        """Test that the prompt contains the question and answer."""
        question = "What is aspirin used for?"
        answer = "Pain relief and anti-inflammatory."
        messages = build_self_eval_prompt(question, answer, include_few_shot=False)

        user_message = messages[-1]["content"]
        assert question in user_message
        assert answer in user_message


class TestFewShotExamples:
    """Tests for few-shot example structure."""

    def test_few_shot_examples_have_required_fields(self):
        """Test that all few-shot examples have required fields."""
        for ex in FEW_SHOT_EXAMPLES:
            assert "question" in ex
            assert "answer" in ex
            assert "confidence" in ex
            assert "reasoning" in ex

    def test_few_shot_examples_have_valid_confidence(self):
        """Test that all confidence scores are in valid range."""
        for ex in FEW_SHOT_EXAMPLES:
            assert 0.0 <= ex["confidence"] <= 1.0


class TestSelfVerificationAnalyzer:
    """Tests for SelfVerificationAnalyzer class."""

    def test_analyzer_initialization(self):
        """Test analyzer can be initialized with mock adapter."""
        adapter = MockAdapter()
        analyzer = SelfVerificationAnalyzer(adapter)
        assert analyzer.adapter is adapter
        assert analyzer.include_few_shot is True
        assert analyzer.default_timeout == 30

    def test_analyzer_initialization_custom_params(self):
        """Test analyzer initialization with custom parameters."""
        adapter = MockAdapter()
        analyzer = SelfVerificationAnalyzer(
            adapter,
            include_few_shot=False,
            default_timeout=60,
        )
        assert analyzer.include_few_shot is False
        assert analyzer.default_timeout == 60

    def test_evaluate_returns_result(self):
        """Test that evaluate returns a SelfVerificationResult."""
        adapter = MockAdapter()
        analyzer = SelfVerificationAnalyzer(adapter)

        result = analyzer.evaluate(
            question="What is the treatment for hypertension?",
            answer="Lifestyle modifications and antihypertensive medications.",
            question_id="q1",
            domain_id="cardiology",
        )

        assert isinstance(result, SelfVerificationResult)
        assert result.question_id == "q1"
        assert result.domain_id == "cardiology"
        assert result.original_question == "What is the treatment for hypertension?"
        assert result.original_answer == "Lifestyle modifications and antihypertensive medications."

    def test_evaluate_batch_returns_list(self):
        """Test that evaluate_batch returns a list of results."""
        adapter = MockAdapter()
        analyzer = SelfVerificationAnalyzer(adapter)

        items = [
            {
                "question": "Q1",
                "answer": "A1",
                "question_id": "q1",
                "domain_id": "d1",
            },
            {
                "question": "Q2",
                "answer": "A2",
                "question_id": "q2",
                "domain_id": "d2",
            },
        ]

        results = analyzer.evaluate_batch(items)
        assert isinstance(results, list)
        assert len(results) == 2
        assert all(isinstance(r, SelfVerificationResult) for r in results)


class TestSelfVerificationResult:
    """Tests for SelfVerificationResult dataclass."""

    def test_result_dataclass_fields(self):
        """Test that result has all required fields."""
        result = SelfVerificationResult(
            question_id="q1",
            domain_id="d1",
            original_question="What is X?",
            original_answer="X is Y.",
            confidence_score=0.75,
            reasoning="Moderate confidence.",
            raw_response="CONFIDENCE: 0.75",
        )

        assert result.question_id == "q1"
        assert result.domain_id == "d1"
        assert result.confidence_score == 0.75
        assert result.reasoning == "Moderate confidence."
        assert result.raw_response == "CONFIDENCE: 0.75"

    def test_result_with_medical_keywords(self):
        """Test that medical keywords are handled correctly."""
        adapter = MockAdapter()
        analyzer = SelfVerificationAnalyzer(adapter)

        result = analyzer.evaluate(
            question="What are the symptoms of diabetes?",
            answer="Common symptoms include increased thirst, frequent urination, and fatigue.",
            question_id="q1",
            domain_id="endocrinology",
        )

        # Mock adapter returns response based on keywords
        assert isinstance(result.confidence_score, float)
        assert result.original_question == "What are the symptoms of diabetes?"


class TestConfidenceScoreRanges:
    """Tests for confidence score range handling."""

    def test_parse_various_score_formats(self):
        """Test parsing various score formats."""
        # 0.5 format
        score, _ = parse_confidence_score("CONFIDENCE: 0.5\nREASONING: test")
        assert score == 0.5

        # 0.85 format
        score, _ = parse_confidence_score("CONFIDENCE: 0.85\nREASONING: test")
        assert score == 0.85

        # 1.0 format
        score, _ = parse_confidence_score("CONFIDENCE: 1.0\nREASONING: test")
        assert score == 1.0

        # Just 0 format
        score, _ = parse_confidence_score("CONFIDENCE: 0\nREASONING: test")
        assert score == 0.0