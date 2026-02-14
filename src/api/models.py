"""
Pydantic models for API request/response schemas.
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ============== Query Models ==============

class QueryRequest(BaseModel):
    """Request schema for RAG queries."""
    
    query: str = Field(..., min_length=1, max_length=2000, description="Search query")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="Optional filters")
    stream: bool = Field(default=False, description="Enable streaming response")
    include_sources: bool = Field(default=True, description="Include source citations")
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "How does RAG work?",
                "top_k": 5,
                "stream": False,
            }
        }


class SourceCitation(BaseModel):
    """Citation for a source document."""
    
    index: int
    document_id: str
    document_title: str
    chunk_index: int
    score: float
    preview: str


class QueryResponse(BaseModel):
    """Response schema for RAG queries."""
    
    query: str
    answer: str
    sources: List[SourceCitation]
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "How does RAG work?",
                "answer": "RAG (Retrieval-Augmented Generation) combines...",
                "sources": [{"index": 1, "document_id": "doc1", "document_title": "RAG Guide", "chunk_index": 0, "score": 0.95, "preview": "RAG is a technique..."}],
                "retrieval_time_ms": 45.2,
                "generation_time_ms": 350.1,
                "total_time_ms": 395.3,
            }
        }


# ============== Ingestion Models ==============

class IngestRequest(BaseModel):
    """Request schema for document ingestion."""
    
    content: Optional[str] = Field(default=None, description="Text content to ingest")
    file_path: Optional[str] = Field(default=None, description="Path to file to ingest")
    title: Optional[str] = Field(default=None, description="Document title")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "content": "This is sample documentation about RAG systems...",
                "title": "RAG Documentation",
                "metadata": {"category": "technical", "version": "1.0"},
            }
        }


class IngestResponse(BaseModel):
    """Response schema for document ingestion."""
    
    document_id: str
    title: str
    chunks_created: int
    processing_time_ms: float
    status: str


class BatchIngestRequest(BaseModel):
    """Request for batch document ingestion."""
    
    documents: List[IngestRequest] = Field(..., min_length=1, max_length=100)


class BatchIngestResponse(BaseModel):
    """Response for batch ingestion."""
    
    total_documents: int
    successful: int
    failed: int
    documents: List[IngestResponse]
    total_time_ms: float


# ============== Feedback Models ==============

class FeedbackRequest(BaseModel):
    """Request schema for user feedback."""
    
    query_id: Optional[str] = Field(default=None, description="ID of the query")
    query: str = Field(..., description="The query text")
    rating: int = Field(..., ge=1, le=5, description="Rating 1-5")
    helpful: bool = Field(..., description="Was the response helpful?")
    comment: Optional[str] = Field(default=None, max_length=1000, description="Optional comment")


class FeedbackResponse(BaseModel):
    """Response for feedback submission."""
    
    feedback_id: str
    message: str
    timestamp: datetime


# ============== Stats Models ==============

class SystemStats(BaseModel):
    """System statistics."""
    
    total_documents: int
    total_chunks: int
    total_queries: int
    avg_query_time_ms: float
    avg_retrieval_time_ms: float
    avg_generation_time_ms: float
    uptime_seconds: float


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str
    version: str
    llm_available: bool
    vector_store_available: bool
    timestamp: datetime
