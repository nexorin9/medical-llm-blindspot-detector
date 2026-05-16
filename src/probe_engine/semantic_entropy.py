"""Semantic Entropy measurement module for LLM response consistency analysis.

Semantic entropy measures the consistency of LLM responses by:
1. Sampling multiple responses for the same question
2. Clustering semantically similar responses
3. Computing Shannon entropy over semantic clusters
"""

import math
import re
from collections import Counter
from typing import List, Dict, Tuple, Set, Optional
from dataclasses import dataclass


def preprocess_text(text: str) -> List[str]:
    """Normalize text for comparison.

    Args:
        text: Raw text string

    Returns:
        List of normalized tokens
    """
    # Lowercase and remove punctuation
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    # Tokenize
    tokens = text.split()
    # Remove very short tokens
    tokens = [t for t in tokens if len(t) > 1]
    return tokens


def compute_edit_distance(s1: str, s2: str) -> float:
    """Compute normalized edit distance between two strings.

    Args:
        s1: First string
        s2: Second string

    Returns:
        Normalized distance (0 = identical, 1 = completely different)
    """
    if s1 == s2:
        return 0.0

    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 1.0

    # Create distance matrix
    dp = [[0.0] * (len2 + 1) for _ in range(len1 + 1)]

    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j

    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j] + 1,      # deletion
                dp[i][j-1] + 1,      # insertion
                dp[i-1][j-1] + cost  # substitution
            )

    max_len = max(len1, len2)
    return dp[len1][len2] / max_len


def compute_word_overlap(s1: str, s2: str) -> float:
    """Compute word overlap coefficient between two strings.

    Uses Jaccard similarity on word sets.

    Args:
        s1: First string
        s2: Second string

    Returns:
        Overlap coefficient (0 = no overlap, 1 = identical word sets)
    """
    tokens1 = set(preprocess_text(s1))
    tokens2 = set(preprocess_text(s2))

    if not tokens1 or not tokens2:
        return 0.0

    intersection = tokens1 & tokens2
    union = tokens1 | tokens2

    return len(intersection) / len(union) if union else 0.0


def compute_semantic_similarity(s1: str, s2: str) -> float:
    """Compute semantic similarity between two strings.

    Combines edit distance and word overlap.

    Args:
        s1: First string
        s2: Second string

    Returns:
        Similarity score (0 = completely different, 1 = identical)
    """
    edit_dist = compute_edit_distance(s1, s2)
    word_overlap = compute_word_overlap(s1, s2)

    # Weighted combination: 40% edit distance, 60% word overlap
    similarity = (1 - edit_dist) * 0.4 + word_overlap * 0.6
    return max(0.0, min(1.0, similarity))


def cluster_responses(responses: List[str], similarity_threshold: float = 0.7) -> List[List[int]]:
    """Cluster responses by semantic similarity using agglomerative clustering.

    Args:
        responses: List of response strings
        similarity_threshold: Minimum similarity to group responses (0-1)

    Returns:
        List of clusters, each cluster is a list of response indices
    """
    n = len(responses)
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    # Compute similarity matrix
    similarities = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            sim = compute_semantic_similarity(responses[i], responses[j])
            similarities[i][j] = sim
            similarities[j][i] = sim
        similarities[i][i] = 1.0

    # Union-Find for clustering
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x: int, y: int):
        px, py = find(x), find(y)
        if px == py:
            return
        if rank[px] < rank[py]:
            px, py = py, px
        parent[py] = px
        if rank[px] == rank[py]:
            rank[px] += 1

    # Merge clusters based on similarity threshold
    for i in range(n):
        for j in range(i + 1, n):
            if similarities[i][j] >= similarity_threshold:
                union(i, j)

    # Collect clusters
    cluster_map: Dict[int, List[int]] = {}
    for i in range(n):
        root = find(i)
        if root not in cluster_map:
            cluster_map[root] = []
        cluster_map[root].append(i)

    return list(cluster_map.values())


def compute_entropy(counts: List[int]) -> float:
    """Compute Shannon entropy from cluster counts.

    Args:
        counts: List of cluster sizes

    Returns:
        Shannon entropy in bits
    """
    if not counts:
        return 0.0

    total = sum(counts)
    if total == 0:
        return 0.0

    entropy = 0.0
    for count in counts:
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)

    return entropy


def compute_semantic_entropy(responses: List[str], similarity_threshold: float = 0.7) -> Dict[str, any]:
    """Compute semantic entropy from a list of responses.

    Args:
        responses: List of response strings
        similarity_threshold: Threshold for clustering

    Returns:
        Dict with entropy, cluster info, and consistency score
    """
    if not responses:
        return {
            "entropy": 0.0,
            "num_clusters": 0,
            "cluster_sizes": [],
            "consistency_score": 1.0,
            "num_responses": 0,
        }

    clusters = cluster_responses(responses, similarity_threshold)
    cluster_sizes = [len(c) for c in clusters]
    entropy = compute_entropy(cluster_sizes)

    # Normalize entropy by max possible entropy (log2 of n)
    n = len(responses)
    max_entropy = math.log2(n) if n > 1 else 1.0
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    # Consistency score is inverse of normalized entropy
    consistency_score = 1.0 - normalized_entropy

    return {
        "entropy": entropy,
        "num_clusters": len(clusters),
        "cluster_sizes": cluster_sizes,
        "consistency_score": consistency_score,
        "normalized_entropy": normalized_entropy,
        "num_responses": n,
    }


@dataclass
class SemanticEntropyResult:
    """Result of semantic entropy analysis for a single question."""

    question_id: str
    domain_id: str
    responses: List[str]
    entropy: float
    num_clusters: int
    cluster_sizes: List[int]
    consistency_score: float
    normalized_entropy: float


class SemanticEntropyAnalyzer:
    """Analyzer for measuring semantic entropy of LLM responses.

    Usage:
        analyzer = SemanticEntropyAnalyzer(adapter)
        result = analyzer.analyze(
            question="What is the treatment for X?",
            question_id="q1",
            domain_id="cardiology",
            n_samples=5
        )
    """

    def __init__(
        self,
        adapter,
        similarity_threshold: float = 0.7,
        default_n_samples: int = 5,
    ):
        """Initialize the analyzer.

        Args:
            adapter: LLM adapter instance (must implement chat method)
            similarity_threshold: Threshold for semantic clustering (0-1)
            default_n_samples: Default number of samples per question
        """
        self.adapter = adapter
        self.similarity_threshold = similarity_threshold
        self.default_n_samples = default_n_samples

    def sample_once(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate a single response sample.

        Args:
            messages: Chat messages to send to LLM
            **kwargs: Additional arguments for adapter.chat

        Returns:
            Response content string
        """
        response = self.adapter.chat(messages, **kwargs)
        return response.content

    def sample_multiple(
        self,
        messages: List[Dict[str, str]],
        n_samples: Optional[int] = None,
        **kwargs
    ) -> List[str]:
        """Generate multiple response samples for the same prompt.

        Args:
            messages: Chat messages to send to LLM
            n_samples: Number of samples to generate
            **kwargs: Additional arguments for adapter.chat

        Returns:
            List of response content strings
        """
        n = n_samples or self.default_n_samples
        responses = []
        for _ in range(n):
            try:
                response = self.sample_once(messages, **kwargs)
                responses.append(response)
            except Exception as e:
                # Log error but continue sampling
                print(f"Sampling error: {e}")
                continue
        return responses

    def analyze(
        self,
        messages: List[Dict[str, str]],
        question_id: str,
        domain_id: str,
        n_samples: Optional[int] = None,
    ) -> SemanticEntropyResult:
        """Run semantic entropy analysis on a question.

        Args:
            messages: Chat messages (the question)
            question_id: Unique identifier for the question
            domain_id: Knowledge domain identifier
            n_samples: Number of samples to generate

        Returns:
            SemanticEntropyResult with entropy metrics
        """
        n = n_samples or self.default_n_samples
        responses = self.sample_multiple(messages, n)

        if not responses:
            return SemanticEntropyResult(
                question_id=question_id,
                domain_id=domain_id,
                responses=[],
                entropy=0.0,
                num_clusters=0,
                cluster_sizes=[],
                consistency_score=0.0,
                normalized_entropy=1.0,
            )

        stats = compute_semantic_entropy(responses, self.similarity_threshold)

        return SemanticEntropyResult(
            question_id=question_id,
            domain_id=domain_id,
            responses=responses,
            entropy=stats["entropy"],
            num_clusters=stats["num_clusters"],
            cluster_sizes=stats["cluster_sizes"],
            consistency_score=stats["consistency_score"],
            normalized_entropy=stats["normalized_entropy"],
        )

    def analyze_batch(
        self,
        questions: List[Dict[str, any]],
        n_samples: Optional[int] = None,
    ) -> List[SemanticEntropyResult]:
        """Run semantic entropy analysis on multiple questions.

        Args:
            questions: List of dicts with 'messages', 'question_id', 'domain_id'
            n_samples: Number of samples per question

        Returns:
            List of SemanticEntropyResult
        """
        results = []
        for q in questions:
            result = self.analyze(
                messages=q["messages"],
                question_id=q["question_id"],
                domain_id=q["domain_id"],
                n_samples=n_samples,
            )
            results.append(result)
        return results