"""
Configuration management for the Multimodal RAG System.
Uses Pydantic Settings for type-safe configuration with environment variable support.
"""

from functools import lru_cache
from typing import List, Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )
    
    # LLM Configuration
    llm_provider: Literal["ollama", "openai"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    openai_api_key: str = ""
    openai_model: str = "gpt-4-turbo-preview"
    llm_max_tokens: int = 800  # Increased for comprehensive answers
    llm_temperature: float = 0.7
    llm_timeout: int = 300
    
    # Embedding Configuration
    embedding_provider: Literal["local", "openai", "ollama"] = "ollama"
    embedding_model: str = "nomic-embed-text"
    embedding_dimension: int = 768
    
    # Vector Database - PERSISTENT STORAGE
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "documents"
    use_qdrant_memory: bool = False  # CHANGED: Use persistent storage
    qdrant_path: str = "./data/qdrant"  # NEW: Persistent data path
    
    # Database for feedback and metadata
    database_url: str = "sqlite+aiosqlite:///./data/rag.db"
    feedback_db_path: str = "./data/feedback.db"  # NEW: Feedback storage
    
    # Server Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: List[str] = ["http://localhost:3000", "http://localhost:8000"]
    
    # Retrieval Configuration
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k_retrieval: int = 5  # Increased for better quality
    rerank_top_k: int = 3
    max_context_chunks: int = 3
    
    # Hybrid Search Weights
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    
    # Conversation Memory - NEW
    enable_conversation_memory: bool = True
    max_conversation_turns: int = 5  # Remember last 5 Q&A pairs
    conversation_context_tokens: int = 1000  # Max tokens for conversation context
    
    # Neural Reranking - NEW
    enable_neural_reranking: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = 32
    
    # Hallucination Detection - NEW
    enable_hallucination_detection: bool = True
    hallucination_threshold: float = 0.5  # Confidence threshold
    
    # Feedback Collection - NEW
    enable_feedback_collection: bool = True
    
    # Caching
    enable_query_cache: bool = True
    query_cache_ttl: int = 3600
    enable_embedding_cache: bool = True
    embedding_cache_size: int = 1000
    
    # Logging
    log_level: str = "INFO"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()

