"""
Context Builder for RAG generation.
Assembles retrieved documents into an optimal context for LLM generation.
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from ..retrieval.hybrid_fusion import RetrievalResult


@dataclass
class AssembledContext:
    """Assembled context for LLM generation."""
    
    context_text: str
    sources: List[Dict[str, Any]]
    total_chunks: int
    token_estimate: int
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "context_text": self.context_text,
            "sources": self.sources,
            "total_chunks": self.total_chunks,
            "token_estimate": self.token_estimate,
        }


class ContextBuilder:
    """
    Builds optimal context from retrieved documents.
    
    Features:
    - Token budget management
    - Source deduplication
    - Context ordering (relevance vs chronological)
    - Citation formatting
    """
    
    def __init__(
        self,
        max_tokens: int = 4000,
        chars_per_token: int = 4,
        include_metadata: bool = True,
    ):
        self.max_tokens = max_tokens
        self.chars_per_token = chars_per_token
        self.include_metadata = include_metadata
    
    def build_context(
        self,
        results: List[RetrievalResult],
        query: Optional[str] = None,
        deduplicate: bool = True,
    ) -> AssembledContext:
        """
        Build context from retrieval results, grouped by document.
        
        Args:
            results: List of retrieval results
            query: Original query (for relevance ordering)
            deduplicate: Whether to remove duplicate content
            
        Returns:
            AssembledContext with formatted text and sources
        """
        if not results:
            return AssembledContext(
                context_text="",
                sources=[],
                total_chunks=0,
                token_estimate=0,
            )
        
        # Deduplicate by content similarity (lower threshold to keep diverse content)
        if deduplicate:
            results = self._deduplicate(results, similarity_threshold=0.7)
        
        # Group results by document for better multi-document context
        doc_groups: Dict[str, List[tuple]] = {}
        for i, result in enumerate(results):
            doc_id = result.document_id
            if doc_id not in doc_groups:
                doc_groups[doc_id] = []
            doc_groups[doc_id].append((i + 1, result))
        
        # Build context within token budget, grouped by document
        context_parts = []
        sources = []
        current_chars = 0
        max_chars = self.max_tokens * self.chars_per_token
        source_index = 0
        
        for doc_id, doc_results in doc_groups.items():
            doc_title = doc_results[0][1].document_title
            doc_section = f"📄 **Document: {doc_title}**\n"
            
            for original_idx, result in doc_results:
                source_index += 1
                # Format the chunk with citation
                formatted = self._format_chunk(result, source_index)
                chunk_chars = len(formatted)
                
                # Check if we have room
                if current_chars + chunk_chars + len(doc_section) > max_chars:
                    remaining = max_chars - current_chars
                    if remaining > 200:
                        truncated = formatted[:remaining - 3] + "..."
                        context_parts.append(truncated)
                        sources.append(self._create_source_citation(result, source_index, truncated=True))
                    break
                
                context_parts.append(formatted)
                sources.append(self._create_source_citation(result, source_index))
                current_chars += chunk_chars
        
        context_text = "\n\n---\n\n".join(context_parts)
        token_estimate = len(context_text) // self.chars_per_token
        
        return AssembledContext(
            context_text=context_text,
            sources=sources,
            total_chunks=len(context_parts),
            token_estimate=token_estimate,
        )
    
    def _format_chunk(self, result: RetrievalResult, index: int) -> str:
        """Format a single chunk with metadata and citation marker."""
        parts = [f"[Source {index}]"]
        
        if self.include_metadata:
            if result.document_title:
                parts.append(f"Title: {result.document_title}")
        
        # Trim content to 500 chars for faster LLM processing on CPU
        content = result.content[:500] + "..." if len(result.content) > 500 else result.content
        parts.append(f"\n{content}")
        
        return "\n".join(parts)
    
    def _create_source_citation(
        self,
        result: RetrievalResult,
        index: int,
        truncated: bool = False,
    ) -> Dict[str, Any]:
        """Create a source citation object."""
        return {
            "index": index,
            "document_id": result.document_id,
            "document_title": result.document_title,
            "chunk_index": result.chunk_index,
            "score": result.score,
            "truncated": truncated,
            "preview": result.content[:100] + "..." if len(result.content) > 100 else result.content,
        }
    
    def _deduplicate(
        self,
        results: List[RetrievalResult],
        similarity_threshold: float = 0.9,
    ) -> List[RetrievalResult]:
        """
        Remove near-duplicate results.
        Uses simple overlap-based deduplication.
        """
        if not results:
            return results
        
        unique_results = [results[0]]
        
        for result in results[1:]:
            is_duplicate = False
            result_words = set(result.content.lower().split())
            
            for unique in unique_results:
                unique_words = set(unique.content.lower().split())
                
                # Calculate Jaccard similarity
                intersection = len(result_words & unique_words)
                union = len(result_words | unique_words)
                similarity = intersection / union if union > 0 else 0
                
                if similarity >= similarity_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_results.append(result)
        
        return unique_results
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        return len(text) // self.chars_per_token
    
    def format_for_prompt(
        self,
        context: AssembledContext,
        query: str,
    ) -> str:
        """
        Format context and query into a complete prompt.
        
        Args:
            context: Assembled context
            query: User query
            
        Returns:
            Formatted prompt string
        """
        if not context.context_text:
            return f"Question: {query}\n\nI don't have any relevant context to answer this question."
        
        # Count unique documents
        unique_docs = set(src["document_title"] for src in context.sources)
        doc_count = len(unique_docs)
        
        prompt = f"""You have access to {doc_count} document(s) with {context.total_chunks} relevant sections. Use ALL of them to answer comprehensively.

CONTEXT FROM MULTIPLE SOURCES:
{context.context_text}

QUESTION: {query}

INSTRUCTIONS:
1. **Synthesize information from ALL {doc_count} document(s)** - don't just use one
2. Cite each fact with [Source N] notation
3. If documents provide different information, include all perspectives
4. Structure your answer clearly with the key points from each source
5. If information is missing, state what's not covered

COMPREHENSIVE ANSWER:"""
        
        return prompt
