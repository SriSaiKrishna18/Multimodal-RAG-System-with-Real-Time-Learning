"""
Hybrid Index combining dense and sparse retrieval.
Uses BM25 for sparse retrieval alongside vector similarity search.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi
import numpy as np


@dataclass
class HybridSearchResult:
    """Result from hybrid search."""
    
    id: str
    content: str
    dense_score: float
    sparse_score: float
    combined_score: float
    metadata: Dict[str, Any]
    document_id: str
    chunk_index: int


class SparseIndex:
    """BM25-based sparse index for keyword retrieval."""
    
    def __init__(self):
        self._documents: List[str] = []
        self._doc_ids: List[str] = []
        self._doc_metadata: List[Dict[str, Any]] = []
        self._bm25: Optional[BM25Okapi] = None
        self._tokenized_docs: List[List[str]] = []
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization: lowercase and split on non-alphanumeric."""
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens
    
    def add_documents(
        self,
        ids: List[str],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ):
        """Add documents to the sparse index."""
        for id_, doc, metadata in zip(ids, documents, metadatas):
            self._doc_ids.append(id_)
            self._documents.append(doc)
            self._doc_metadata.append(metadata)
            self._tokenized_docs.append(self._tokenize(doc))
        
        # Rebuild BM25 index
        if self._tokenized_docs:
            self._bm25 = BM25Okapi(self._tokenized_docs)
    
    def search(self, query: str, top_k: int = 10) -> List[tuple]:
        """
        Search using BM25.
        
        Returns:
            List of (id, score, content, metadata) tuples
        """
        if not self._bm25:
            return []
        
        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include non-zero scores
                results.append((
                    self._doc_ids[idx],
                    float(scores[idx]),
                    self._documents[idx],
                    self._doc_metadata[idx],
                ))
        
        return results
    
    def clear(self):
        """Clear the index."""
        self._documents = []
        self._doc_ids = []
        self._doc_metadata = []
        self._bm25 = None
        self._tokenized_docs = []


class HybridIndex:
    """
    Hybrid retrieval combining dense vectors and sparse BM25.
    Implements Reciprocal Rank Fusion (RRF) for score combination.
    """
    
    def __init__(
        self,
        vector_store,  # VectorStore instance
        embedding_service,  # EmbeddingService instance
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        rrf_k: int = 60,
    ):
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_k = rrf_k
        
        self.sparse_index = SparseIndex()
    
    def add_documents(
        self,
        ids: List[str],
        contents: List[str],
        metadatas: List[Dict[str, Any]],
    ):
        """
        Add documents to both dense and sparse indices.
        
        Args:
            ids: Document/chunk IDs
            contents: Text content
            metadatas: Document metadata
        """
        # Generate embeddings
        embeddings = self.embedding_service.embed_documents(contents)
        
        # Add to vector store
        self.vector_store.add_documents(ids, embeddings, contents, metadatas)
        
        # Add to sparse index
        self.sparse_index.add_documents(ids, contents, metadatas)
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        dense_weight: Optional[float] = None,
        sparse_weight: Optional[float] = None,
        use_rrf: bool = True,
    ) -> List[HybridSearchResult]:
        """
        Perform hybrid search combining dense and sparse retrieval.
        
        Args:
            query: Search query
            top_k: Number of results
            dense_weight: Override default dense weight
            sparse_weight: Override default sparse weight
            use_rrf: Use Reciprocal Rank Fusion (vs. weighted sum)
            
        Returns:
            List of HybridSearchResult objects
        """
        dw = dense_weight if dense_weight is not None else self.dense_weight
        sw = sparse_weight if sparse_weight is not None else self.sparse_weight
        
        # Get more candidates for fusion
        candidate_k = top_k * 3
        
        # Dense retrieval
        query_embedding = self.embedding_service.embed_query(query)
        dense_results = self.vector_store.search(query_embedding, top_k=candidate_k)
        
        # Sparse retrieval
        sparse_results = self.sparse_index.search(query, top_k=candidate_k)
        
        if use_rrf:
            return self._rrf_fusion(dense_results, sparse_results, top_k)
        else:
            return self._weighted_fusion(dense_results, sparse_results, dw, sw, top_k)
    
    def _rrf_fusion(
        self,
        dense_results,
        sparse_results,
        top_k: int,
    ) -> List[HybridSearchResult]:
        """
        Reciprocal Rank Fusion for combining results.
        RRF score = sum(1 / (k + rank_i)) for each result list
        """
        # Build score maps
        scores = defaultdict(lambda: {"dense": 0, "sparse": 0, "content": "", "metadata": {}, "doc_id": "", "chunk_idx": 0})
        
        # Process dense results
        for rank, result in enumerate(dense_results):
            id_ = result.id
            scores[id_]["dense"] = 1 / (self.rrf_k + rank + 1)
            scores[id_]["content"] = result.content
            scores[id_]["metadata"] = result.metadata
            scores[id_]["doc_id"] = result.document_id
            scores[id_]["chunk_idx"] = result.chunk_index
        
        # Process sparse results
        for rank, (id_, score, content, metadata) in enumerate(sparse_results):
            scores[id_]["sparse"] = 1 / (self.rrf_k + rank + 1)
            if not scores[id_]["content"]:
                scores[id_]["content"] = content
                scores[id_]["metadata"] = metadata
                scores[id_]["doc_id"] = metadata.get("document_id", "")
                scores[id_]["chunk_idx"] = metadata.get("chunk_index", 0)
        
        # Calculate combined scores
        results = []
        for id_, data in scores.items():
            combined = data["dense"] + data["sparse"]
            results.append(HybridSearchResult(
                id=id_,
                content=data["content"],
                dense_score=data["dense"],
                sparse_score=data["sparse"],
                combined_score=combined,
                metadata=data["metadata"],
                document_id=data["doc_id"],
                chunk_index=data["chunk_idx"],
            ))
        
        # Sort by combined score and return top-k
        results.sort(key=lambda x: x.combined_score, reverse=True)
        return results[:top_k]
    
    def _weighted_fusion(
        self,
        dense_results,
        sparse_results,
        dense_weight: float,
        sparse_weight: float,
        top_k: int,
    ) -> List[HybridSearchResult]:
        """
        Weighted sum fusion for combining results.
        Normalizes scores before combining.
        """
        scores = defaultdict(lambda: {"dense": 0, "sparse": 0, "content": "", "metadata": {}, "doc_id": "", "chunk_idx": 0})
        
        # Normalize dense scores
        dense_max = max((r.score for r in dense_results), default=1)
        for result in dense_results:
            id_ = result.id
            normalized = result.score / dense_max if dense_max > 0 else 0
            scores[id_]["dense"] = normalized
            scores[id_]["content"] = result.content
            scores[id_]["metadata"] = result.metadata
            scores[id_]["doc_id"] = result.document_id
            scores[id_]["chunk_idx"] = result.chunk_index
        
        # Normalize sparse scores
        sparse_max = max((r[1] for r in sparse_results), default=1)
        for id_, score, content, metadata in sparse_results:
            normalized = score / sparse_max if sparse_max > 0 else 0
            scores[id_]["sparse"] = normalized
            if not scores[id_]["content"]:
                scores[id_]["content"] = content
                scores[id_]["metadata"] = metadata
                scores[id_]["doc_id"] = metadata.get("document_id", "")
                scores[id_]["chunk_idx"] = metadata.get("chunk_index", 0)
        
        # Calculate weighted combined scores
        results = []
        for id_, data in scores.items():
            combined = (dense_weight * data["dense"]) + (sparse_weight * data["sparse"])
            results.append(HybridSearchResult(
                id=id_,
                content=data["content"],
                dense_score=data["dense"],
                sparse_score=data["sparse"],
                combined_score=combined,
                metadata=data["metadata"],
                document_id=data["doc_id"],
                chunk_index=data["chunk_idx"],
            ))
        
        results.sort(key=lambda x: x.combined_score, reverse=True)
        return results[:top_k]
    
    def clear(self):
        """Clear both indices."""
        self.vector_store.clear()
        self.sparse_index.clear()
