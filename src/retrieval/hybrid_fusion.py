"""
Hybrid Retriever combining multiple retrieval strategies.
Implements the full retrieval pipeline with re-ranking.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime

from ..indexing import HybridIndex, EmbeddingService, VectorStore
from .query_processor import QueryProcessor, ProcessedQuery


@dataclass
class RetrievalResult:
    """Final result from the retrieval pipeline."""
    
    id: str
    content: str
    score: float
    document_id: str
    document_title: str
    chunk_index: int
    metadata: Dict[str, Any]
    retrieval_method: str  # "dense", "sparse", or "hybrid"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "score": self.score,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "chunk_index": self.chunk_index,
            "metadata": self.metadata,
            "retrieval_method": self.retrieval_method,
        }


@dataclass
class RetrievalResponse:
    """Complete response from retrieval."""
    
    query: str
    processed_query: ProcessedQuery
    results: List[RetrievalResult]
    total_results: int
    retrieval_time_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "processed_query": self.processed_query.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "total_results": self.total_results,
            "retrieval_time_ms": self.retrieval_time_ms,
        }


class HybridRetriever:
    """
    Hybrid retrieval system combining dense and sparse retrieval
    with query processing and optional re-ranking.
    """
    
    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
        hybrid_index: Optional[HybridIndex] = None,
        query_processor: Optional[QueryProcessor] = None,
        enable_reranking: bool = True,
        top_k: int = 10,
    ):
        # Initialize components
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore(
            embedding_dimension=self.embedding_service.dimension
        )
        self.hybrid_index = hybrid_index or HybridIndex(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
        )
        self.query_processor = query_processor or QueryProcessor()
        self.enable_reranking = enable_reranking
        self.top_k = top_k
        
        # Initialize stores
        self.vector_store.initialize()
    
    def index_documents(
        self,
        ids: List[str],
        contents: List[str],
        metadatas: List[Dict[str, Any]],
    ):
        """
        Index documents for retrieval.
        
        Args:
            ids: Document/chunk IDs
            contents: Text content
            metadatas: Document metadata
        """
        self.hybrid_index.add_documents(ids, contents, metadatas)
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        rerank: Optional[bool] = None,
    ) -> RetrievalResponse:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User search query
            top_k: Number of results to return
            filters: Optional filter conditions
            rerank: Override reranking setting
            
        Returns:
            RetrievalResponse with ranked results
        """
        import time
        start_time = time.time()
        
        k = top_k or self.top_k
        should_rerank = rerank if rerank is not None else self.enable_reranking
        
        # Process query
        processed = self.query_processor.process(query)
        
        # Rewrite query for better retrieval
        retrieval_query = self.query_processor.rewrite_for_retrieval(query)
        
        # Merge filters from query processing and explicit filters
        merged_filters = {**processed.filters, **(filters or {})}
        
        # Perform hybrid search (get more for reranking)
        search_k = k * 2 if should_rerank else k
        hybrid_results = self.hybrid_index.search(
            query=retrieval_query,
            top_k=search_k,
        )
        
        # Convert to RetrievalResult objects
        results = []
        for hr in hybrid_results:
            results.append(RetrievalResult(
                id=hr.id,
                content=hr.content,
                score=hr.combined_score,
                document_id=hr.document_id,
                document_title=hr.metadata.get("document_title", "Unknown"),
                chunk_index=hr.chunk_index,
                metadata=hr.metadata,
                retrieval_method="hybrid",
            ))
        
        # Apply reranking if enabled
        if should_rerank and results:
            results = self._rerank(query, results)
        
        # Apply filters
        if merged_filters:
            results = self._apply_filters(results, merged_filters)
        
        # Limit to top_k
        results = results[:k]
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return RetrievalResponse(
            query=query,
            processed_query=processed,
            results=results,
            total_results=len(results),
            retrieval_time_ms=elapsed_ms,
        )
    
    def _rerank(
        self,
        query: str,
        results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """
        Re-rank results using a cross-encoder or heuristics.
        For now, uses heuristic-based reranking.
        Production systems would use a cross-encoder model.
        """
        query_terms = set(query.lower().split())
        
        for result in results:
            # Boost score based on query term matches
            content_terms = set(result.content.lower().split())
            overlap = len(query_terms & content_terms)
            term_boost = overlap / len(query_terms) if query_terms else 0
            
            # Boost for title matches
            title = result.document_title.lower()
            title_boost = 0.2 if any(t in title for t in query_terms) else 0
            
            # Boost for exact phrase matches
            phrase_boost = 0.3 if query.lower() in result.content.lower() else 0
            
            # Apply boosts
            result.score = result.score * (1 + term_boost + title_boost + phrase_boost)
        
        # Re-sort by adjusted score
        results.sort(key=lambda x: x.score, reverse=True)
        
        return results
    
    def _apply_filters(
        self,
        results: List[RetrievalResult],
        filters: Dict[str, Any],
    ) -> List[RetrievalResult]:
        """Apply filters to results."""
        filtered = []
        
        for result in results:
            match = True
            
            for key, value in filters.items():
                if key in result.metadata:
                    if result.metadata[key] != value:
                        match = False
                        break
            
            if match:
                filtered.append(result)
        
        return filtered
    
    def get_document_context(
        self,
        document_id: str,
        chunk_index: int,
        context_window: int = 1,
    ) -> List[str]:
        """
        Get surrounding context for a chunk.
        Useful for expanding retrieved chunks.
        """
        # This would query for adjacent chunks
        # For now, return empty list
        # In production, would fetch from database
        return []
    
    def clear_index(self):
        """Clear all indexed documents."""
        self.hybrid_index.clear()
