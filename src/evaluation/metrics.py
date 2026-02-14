"""
Standard IR and RAG evaluation metrics.
Implements NDCG, MRR, Recall@K, and answer quality metrics.
"""

import math
from typing import List, Dict, Set, Optional
from dataclasses import dataclass, field


@dataclass
class RetrievalMetrics:
    """Container for retrieval evaluation metrics."""
    ndcg_at_k: Dict[int, float] = field(default_factory=dict)  # NDCG@1, @3, @5, @10
    mrr: float = 0.0  # Mean Reciprocal Rank
    recall_at_k: Dict[int, float] = field(default_factory=dict)  # Recall@1, @3, @5, @10
    precision_at_k: Dict[int, float] = field(default_factory=dict)  # Precision@K
    hit_rate_at_k: Dict[int, float] = field(default_factory=dict)  # Hit Rate@K
    
    def to_dict(self) -> Dict:
        return {
            "ndcg@1": self.ndcg_at_k.get(1, 0),
            "ndcg@3": self.ndcg_at_k.get(3, 0),
            "ndcg@5": self.ndcg_at_k.get(5, 0),
            "ndcg@10": self.ndcg_at_k.get(10, 0),
            "mrr": self.mrr,
            "recall@1": self.recall_at_k.get(1, 0),
            "recall@3": self.recall_at_k.get(3, 0),
            "recall@5": self.recall_at_k.get(5, 0),
            "recall@10": self.recall_at_k.get(10, 0),
            "precision@1": self.precision_at_k.get(1, 0),
            "precision@5": self.precision_at_k.get(5, 0),
            "hit_rate@1": self.hit_rate_at_k.get(1, 0),
            "hit_rate@5": self.hit_rate_at_k.get(5, 0),
        }


@dataclass
class AnswerQualityMetrics:
    """Container for answer quality metrics (LLM-as-judge)."""
    relevance: float = 0.0  # How well answer addresses query (1-5)
    completeness: float = 0.0  # Coverage of important points (1-5)
    accuracy: float = 0.0  # Factual correctness (1-5)
    citation_quality: float = 0.0  # Quality of source citations (1-5)
    fluency: float = 0.0  # Language quality (1-5)
    overall: float = 0.0  # Overall average
    
    def to_dict(self) -> Dict:
        return {
            "relevance": self.relevance,
            "completeness": self.completeness,
            "accuracy": self.accuracy,
            "citation_quality": self.citation_quality,
            "fluency": self.fluency,
            "overall": self.overall,
        }


def calculate_dcg(relevance_scores: List[float], k: int) -> float:
    """
    Calculate Discounted Cumulative Gain at K.
    Uses log2(i+1) discount factor.
    """
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k]):
        # Use (2^rel - 1) / log2(i+2) for graded relevance
        # For binary relevance, this simplifies to rel / log2(i+2)
        if rel > 0:
            dcg += rel / math.log2(i + 2)
    return dcg


def calculate_ndcg(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    relevance_scores: Optional[Dict[str, float]] = None,
    k: int = 10
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain at K.
    
    Args:
        retrieved_ids: List of retrieved document/chunk IDs in ranked order
        relevant_ids: Set of ground truth relevant IDs
        relevance_scores: Optional dict of ID -> relevance score (for graded relevance)
        k: Cutoff for evaluation
        
    Returns:
        NDCG@K score between 0 and 1
    """
    if not relevant_ids:
        return 0.0
    
    k = min(k, len(retrieved_ids))
    
    # Get relevance scores for retrieved items
    if relevance_scores:
        retrieved_scores = [relevance_scores.get(doc_id, 0) for doc_id in retrieved_ids[:k]]
    else:
        # Binary relevance
        retrieved_scores = [1.0 if doc_id in relevant_ids else 0.0 for doc_id in retrieved_ids[:k]]
    
    # Calculate DCG
    dcg = calculate_dcg(retrieved_scores, k)
    
    # Calculate ideal DCG (perfect ranking)
    if relevance_scores:
        ideal_scores = sorted([relevance_scores.get(doc_id, 0) for doc_id in relevant_ids], reverse=True)
    else:
        ideal_scores = [1.0] * len(relevant_ids)
    
    idcg = calculate_dcg(ideal_scores, k)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def calculate_mrr(retrieved_ids: List[str], relevant_ids: Set[str]) -> float:
    """
    Calculate Mean Reciprocal Rank.
    Returns 1/rank of first relevant result, or 0 if none found.
    """
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def calculate_recall_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """
    Calculate Recall at K.
    Proportion of relevant items found in top-K results.
    """
    if not relevant_ids:
        return 0.0
    
    retrieved_set = set(retrieved_ids[:k])
    found = len(retrieved_set & relevant_ids)
    return found / len(relevant_ids)


def calculate_precision_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """
    Calculate Precision at K.
    Proportion of top-K results that are relevant.
    """
    if k == 0:
        return 0.0
    
    retrieved_subset = retrieved_ids[:k]
    if not retrieved_subset:
        return 0.0
    
    relevant_count = sum(1 for doc_id in retrieved_subset if doc_id in relevant_ids)
    return relevant_count / len(retrieved_subset)


def calculate_hit_rate_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """
    Calculate Hit Rate at K.
    1 if at least one relevant item in top-K, 0 otherwise.
    """
    retrieved_set = set(retrieved_ids[:k])
    return 1.0 if retrieved_set & relevant_ids else 0.0


def calculate_all_retrieval_metrics(
    retrieved_ids: List[str],
    relevant_ids: Set[str],
    k_values: List[int] = [1, 3, 5, 10]
) -> RetrievalMetrics:
    """
    Calculate all retrieval metrics for a single query.
    
    Args:
        retrieved_ids: Ranked list of retrieved IDs
        relevant_ids: Set of ground truth relevant IDs
        k_values: List of K values to evaluate at
        
    Returns:
        RetrievalMetrics with all computed values
    """
    metrics = RetrievalMetrics()
    
    # MRR
    metrics.mrr = calculate_mrr(retrieved_ids, relevant_ids)
    
    # Metrics at each K
    for k in k_values:
        metrics.ndcg_at_k[k] = calculate_ndcg(retrieved_ids, relevant_ids, k=k)
        metrics.recall_at_k[k] = calculate_recall_at_k(retrieved_ids, relevant_ids, k)
        metrics.precision_at_k[k] = calculate_precision_at_k(retrieved_ids, relevant_ids, k)
        metrics.hit_rate_at_k[k] = calculate_hit_rate_at_k(retrieved_ids, relevant_ids, k)
    
    return metrics


def aggregate_retrieval_metrics(metrics_list: List[RetrievalMetrics]) -> RetrievalMetrics:
    """
    Aggregate metrics across multiple queries by averaging.
    """
    if not metrics_list:
        return RetrievalMetrics()
    
    n = len(metrics_list)
    aggregated = RetrievalMetrics()
    
    # Average MRR
    aggregated.mrr = sum(m.mrr for m in metrics_list) / n
    
    # Average each K-based metric
    all_k_values = set()
    for m in metrics_list:
        all_k_values.update(m.ndcg_at_k.keys())
    
    for k in all_k_values:
        aggregated.ndcg_at_k[k] = sum(m.ndcg_at_k.get(k, 0) for m in metrics_list) / n
        aggregated.recall_at_k[k] = sum(m.recall_at_k.get(k, 0) for m in metrics_list) / n
        aggregated.precision_at_k[k] = sum(m.precision_at_k.get(k, 0) for m in metrics_list) / n
        aggregated.hit_rate_at_k[k] = sum(m.hit_rate_at_k.get(k, 0) for m in metrics_list) / n
    
    return aggregated
