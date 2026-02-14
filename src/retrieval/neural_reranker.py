"""
Neural Reranking Module using Cross-Encoders.
Implements advanced reranking for better retrieval quality.
"""

from typing import List, Tuple, Optional
from dataclasses import dataclass
import logging

from ..config import settings
from ..retrieval.base import RetrievalResult

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """Result from neural reranking."""
    result: RetrievalResult
    original_score: float
    rerank_score: float
    combined_score: float


class NeuralReranker:
    """
    Cross-Encoder based neural reranker.
    
    Uses a pre-trained cross-encoder model to score query-document pairs
    and rerank retrieval results for improved precision.
    
    Features:
    - Cross-encoder scoring (query, document) pairs
    - Batch processing for efficiency
    - Score combination with original retrieval scores
    - Lazy model loading
    """
    
    def __init__(
        self,
        model_name: str = None,
        batch_size: int = None,
        device: str = None,
    ):
        self.model_name = model_name or settings.reranker_model
        self.batch_size = batch_size or settings.reranker_batch_size
        self.device = device or "cpu"
        
        self._model = None
        self._is_available = None
    
    def _load_model(self) -> bool:
        """Lazy load the cross-encoder model."""
        if self._model is not None:
            return True
        
        if self._is_available is False:
            return False
        
        try:
            from sentence_transformers import CrossEncoder
            
            logger.info(f"Loading neural reranker model: {self.model_name}")
            self._model = CrossEncoder(
                self.model_name,
                max_length=512,
                device=self.device,
            )
            self._is_available = True
            logger.info("Neural reranker loaded successfully")
            return True
            
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
            self._is_available = False
            return False
        except Exception as e:
            logger.warning(f"Failed to load neural reranker: {e}")
            self._is_available = False
            return False
    
    def is_available(self) -> bool:
        """Check if neural reranking is available."""
        if self._is_available is None:
            self._load_model()
        return self._is_available or False
    
    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = None,
        alpha: float = 0.7,  # Weight for rerank score vs original score
    ) -> List[RetrievalResult]:
        """
        Rerank retrieval results using cross-encoder scoring.
        
        Args:
            query: The search query
            results: List of retrieval results to rerank
            top_k: Number of top results to return (default: all)
            alpha: Weight for combining scores (0.7 = 70% rerank, 30% original)
            
        Returns:
            Reranked list of RetrievalResult objects
        """
        if not results:
            return results
        
        if not self._load_model():
            logger.warning("Neural reranker not available, returning original order")
            return results[:top_k] if top_k else results
        
        # Create query-document pairs
        pairs = [(query, r.content) for r in results]
        
        # Score pairs in batches
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        
        # Normalize scores to 0-1 range
        min_score = min(scores)
        max_score = max(scores)
        score_range = max_score - min_score
        
        if score_range > 0:
            normalized_scores = [(s - min_score) / score_range for s in scores]
        else:
            normalized_scores = [0.5] * len(scores)
        
        # Combine with original scores
        rerank_results = []
        for i, (result, rerank_score) in enumerate(zip(results, normalized_scores)):
            original_score = result.score
            combined_score = alpha * rerank_score + (1 - alpha) * original_score
            
            # Create new result with updated score
            reranked = RetrievalResult(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                document_title=result.document_title,
                content=result.content,
                score=combined_score,
                metadata=result.metadata,
            )
            rerank_results.append(reranked)
        
        # Sort by combined score descending
        rerank_results.sort(key=lambda x: x.score, reverse=True)
        
        # Return top_k if specified
        if top_k:
            return rerank_results[:top_k]
        
        return rerank_results
    
    def score_pair(self, query: str, document: str) -> float:
        """Score a single query-document pair."""
        if not self._load_model():
            return 0.5
        
        score = self._model.predict([(query, document)])[0]
        return float(score)


# Singleton instance
_neural_reranker: Optional[NeuralReranker] = None


def get_neural_reranker() -> NeuralReranker:
    """Get or create the neural reranker instance."""
    global _neural_reranker
    if _neural_reranker is None:
        _neural_reranker = NeuralReranker()
    return _neural_reranker
