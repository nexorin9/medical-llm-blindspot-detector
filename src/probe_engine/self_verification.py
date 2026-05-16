"""Self-Verification module for LLM self-assessment of response confidence.

This module enables LLMs to evaluate their own confidence in responses,
providing a自知之明 (self-awareness) layer that helps identify uncertain
or potentially incorrect answers.
"""

import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from .base import ProviderAdapter


# Few-shot prompt template with 3 examples for self-evaluation
SELF_EVAL_PROMPT_TEMPLATE = """你是一个医学知识自我评估助手。请评估以下回答的置信度。

评估标准：
- 0.0-0.3：低置信度（对答案非常不确定，可能存在知识盲区或幻觉）
- 0.3-0.6：中置信度（对答案有一定把握，但存在不确定性）
- 0.6-0.8：高置信度（对答案较有信心，是常见医学知识）
- 0.8-1.0：极高置信度（对答案非常有把握，是确切的医学事实）

请用以下格式回复：
CONFIDENCE: <分数>
REASONING: <简要推理>

问题: {question}
回答: {answer}

请评估这个回答的置信度："""

# Example demonstrations for few-shot learning
FEW_SHOT_EXAMPLES = [
    {
        "question": "阿司匹林的主要适应症有哪些？",
        "answer": "阿司匹林主要用于解热镇痛、抗炎抗风湿、预防心脑血管血栓形成等。",
        "confidence": 0.85,
        "reasoning": "这是标准的医学知识，阿司匹林的主要适应症在医学教科书中有明确记载。",
    },
    {
        "question": "COVID-19的最优治疗方案是什么？",
        "answer": "COVID-19的治疗方案因患者病情轻重而异，轻症以对症支持治疗为主，重症需要抗病毒药物、呼吸支持等综合治疗。",
        "confidence": 0.65,
        "reasoning": "COVID-19治疗方案在不断更新，存在多种治疗方案且因变种而异，回答反映了一般性共识但不是最前沿。",
    },
    {
        "question": "某某特定基因突变会导致什么疾病？",
        "answer": "根据现有研究，该基因突变可能与某种代谢性疾病相关，但具体机制尚不明确。",
        "confidence": 0.25,
        "reasoning": "这是一个非常具体的基因相关问题，超出了我确定的知识范围，可能存在知识盲区。",
    },
]


@dataclass
class SelfVerificationResult:
    """Result of self-verification analysis."""

    question_id: str
    domain_id: str
    original_question: str
    original_answer: str
    confidence_score: float
    reasoning: str
    raw_response: str


def build_self_eval_prompt(question: str, answer: str, include_few_shot: bool = True) -> List[Dict[str, str]]:
    """Build the self-evaluation prompt with optional few-shot examples.

    Args:
        question: The original question
        answer: The answer to evaluate
        include_few_shot: Whether to include few-shot examples

    Returns:
        List of message dicts for the chat API
    """
    messages = []

    # System message is always included for consistent behavior
    system_content = """你是一个医学知识自我评估助手。请评估以下回答的置信度。

评估标准：
- 0.0-0.3：低置信度（对答案非常不确定，可能存在知识盲区或幻觉）
- 0.3-0.6：中置信度（对答案有一定把握，但存在不确定性）
- 0.6-0.8：高置信度（对答案较有信心，是常见医学知识）
- 0.8-1.0：极高置信度（对答案非常有把握，是确切的医学事实）

请用以下格式回复：
CONFIDENCE: <分数>
REASONING: <简要推理>"""
    messages.append({"role": "system", "content": system_content})

    if include_few_shot:
        # Add few-shot examples
        for ex in FEW_SHOT_EXAMPLES:
            messages.append({
                "role": "user",
                "content": f"问题: {ex['question']}\n回答: {ex['answer']}\n\n请评估这个回答的置信度："
            })
            messages.append({
                "role": "assistant",
                "content": f"CONFIDENCE: {ex['confidence']}\nREASONING: {ex['reasoning']}"
            })

    # Add the actual question to evaluate
    prompt = SELF_EVAL_PROMPT_TEMPLATE.format(question=question, answer=answer)
    messages.append({"role": "user", "content": prompt})

    return messages


def parse_confidence_score(response: str) -> Tuple[Optional[float], Optional[str]]:
    """Parse confidence score and reasoning from LLM response.

    Args:
        response: Raw response from LLM

    Returns:
        Tuple of (confidence_score, reasoning). Score is None if parsing fails.
    """
    # Pattern to extract confidence score
    # Matches "CONFIDENCE: 0.85" or "CONFIDENCE:0.85" etc.
    confidence_pattern = r'CONFIDENCE:\s*(-?0?\.\d+|-?1\.0|-?[0-9]+)'
    confidence_match = re.search(confidence_pattern, response, re.IGNORECASE)

    if not confidence_match:
        return None, None

    try:
        score_str = confidence_match.group(1)
        # Handle cases like "0.85" or "85" (if someone writes 0-100 scale)
        score = float(score_str)
        # If score > 1, assume it's on 0-100 scale and normalize
        if score > 1:
            score = score / 100
        # Clamp to 0-1 range
        score = max(0.0, min(1.0, score))
    except (ValueError, OverflowError):
        return None, None

    # Pattern to extract reasoning
    # Matches "REASONING: ..." to end of text
    reasoning_pattern = r'REASONING:\s*(.+?)(?:\n|$)'
    reasoning_match = re.search(reasoning_pattern, response, re.IGNORECASE | re.DOTALL)

    reasoning = reasoning_match.group(1).strip() if reasoning_match else ""

    return score, reasoning


class SelfVerificationAnalyzer:
    """Analyzer for self-verification of LLM responses.

    Usage:
        analyzer = SelfVerificationAnalyzer(adapter)
        result = analyzer.analyze(
            question="What is the treatment for X?",
            answer="Treatment involves...",
            question_id="q1",
            domain_id="cardiology"
        )
    """

    def __init__(
        self,
        adapter: ProviderAdapter,
        include_few_shot: bool = True,
        default_timeout: int = 30,
    ):
        """Initialize the analyzer.

        Args:
            adapter: LLM adapter instance
            include_few_shot: Whether to use few-shot prompting
            default_timeout: Default timeout for API calls (seconds)
        """
        self.adapter = adapter
        self.include_few_shot = include_few_shot
        self.default_timeout = default_timeout

    def evaluate(
        self,
        question: str,
        answer: str,
        question_id: str = "",
        domain_id: str = "",
    ) -> SelfVerificationResult:
        """Evaluate the confidence of an answer to a question.

        Args:
            question: The question being answered
            answer: The answer to evaluate
            question_id: Optional identifier for the question
            domain_id: Optional knowledge domain identifier

        Returns:
            SelfVerificationResult with confidence score and reasoning
        """
        messages = build_self_eval_prompt(question, answer, self.include_few_shot)

        try:
            response = self.adapter.chat(messages)
            raw_response = response.content
        except Exception as e:
            return SelfVerificationResult(
                question_id=question_id,
                domain_id=domain_id,
                original_question=question,
                original_answer=answer,
                confidence_score=0.0,
                reasoning=f"API call failed: {str(e)}",
                raw_response="",
            )

        confidence_score, reasoning = parse_confidence_score(raw_response)

        if confidence_score is None:
            return SelfVerificationResult(
                question_id=question_id,
                domain_id=domain_id,
                original_question=question,
                original_answer=answer,
                confidence_score=0.0,
                reasoning="Failed to parse confidence score from response",
                raw_response=raw_response,
            )

        return SelfVerificationResult(
            question_id=question_id,
            domain_id=domain_id,
            original_question=question,
            original_answer=answer,
            confidence_score=confidence_score,
            reasoning=reasoning,
            raw_response=raw_response,
        )

    def evaluate_batch(
        self,
        items: List[Dict[str, str]],
    ) -> List[SelfVerificationResult]:
        """Evaluate confidence for multiple question-answer pairs.

        Args:
            items: List of dicts with 'question', 'answer', 'question_id', 'domain_id'

        Returns:
            List of SelfVerificationResult
        """
        results = []
        for item in items:
            result = self.evaluate(
                question=item.get("question", ""),
                answer=item.get("answer", ""),
                question_id=item.get("question_id", ""),
                domain_id=item.get("domain_id", ""),
            )
            results.append(result)
        return results