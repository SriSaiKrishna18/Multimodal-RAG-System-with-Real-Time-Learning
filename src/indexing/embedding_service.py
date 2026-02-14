"""
Embedding Service for generating vector embeddings.
Supports local models (Sentence Transformers) and OpenAI embeddings.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Union
import numpy as np

from ..config import settings


class BaseEmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""
    
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        pass
    
    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query."""
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        pass


class LocalEmbeddingProvider(BaseEmbeddingProvider):
    """Local embedding using Sentence Transformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._dimension = None
    
    def _load_model(self):
        """Lazy load the model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._dimension = self._model.get_sentence_embedding_dimension()
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts."""
        self._load_model()
        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()
    
    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a query."""
        self._load_model()
        embedding = self._model.encode(query, convert_to_numpy=True)
        return embedding.tolist()
    
    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        self._load_model()
        return self._dimension


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI embedding provider."""
    
    DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }
    
    def __init__(
        self, 
        api_key: str,
        model: str = "text-embedding-3-small"
    ):
        self.model = model
        self._client = None
        self._api_key = api_key
    
    def _get_client(self):
        """Lazy load OpenAI client."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self._api_key)
        return self._client
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI API."""
        client = self._get_client()
        
        # OpenAI has a limit on batch size
        batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = client.embeddings.create(
                model=self.model,
                input=batch
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a single query."""
        client = self._get_client()
        response = client.embeddings.create(
            model=self.model,
            input=query
        )
        return response.data[0].embedding
    
    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        return self.DIMENSIONS.get(self.model, 1536)


class OllamaEmbeddingProvider(BaseEmbeddingProvider):
    """Ollama embedding provider - uses Ollama server for embeddings."""
    
    DIMENSIONS = {
        "nomic-embed-text": 768,
        "mxbai-embed-large": 1024,
        "all-minilm": 384,
        "snowflake-arctic-embed": 1024,
    }
    
    def __init__(
        self, 
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text"
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._dimension = self.DIMENSIONS.get(model, 768)
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding from Ollama API."""
        import httpx
        
        response = httpx.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=60.0
        )
        response.raise_for_status()
        return response.json()["embedding"]
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts using Ollama."""
        embeddings = []
        for text in texts:
            embedding = self._get_embedding(text)
            embeddings.append(embedding)
        return embeddings
    
    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a query."""
        return self._get_embedding(query)
    
    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        return self._dimension


class EmbeddingService:
    """
    High-level embedding service with provider abstraction.
    Handles batching, caching, and error recovery.
    """
    
    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ):
        provider = provider or settings.embedding_provider
        model = model or settings.embedding_model
        
        if provider == "openai":
            self._provider = OpenAIEmbeddingProvider(
                api_key=settings.openai_api_key,
                model=model
            )
        elif provider == "ollama":
            self._provider = OllamaEmbeddingProvider(
                base_url=settings.ollama_base_url,
                model=model
            )
        else:
            self._provider = LocalEmbeddingProvider(model_name=model)
        
        self._cache: dict = {}  # Simple in-memory cache
    
    def embed_documents(
        self,
        texts: List[str],
        use_cache: bool = True,
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple documents.
        
        Args:
            texts: List of document texts
            use_cache: Whether to use embedding cache
            
        Returns:
            List of embeddings
        """
        if not texts:
            return []
        
        # Check cache
        if use_cache:
            uncached_indices = []
            embeddings = [None] * len(texts)
            
            for i, text in enumerate(texts):
                cache_key = hash(text)
                if cache_key in self._cache:
                    embeddings[i] = self._cache[cache_key]
                else:
                    uncached_indices.append(i)
            
            # Get uncached embeddings
            if uncached_indices:
                uncached_texts = [texts[i] for i in uncached_indices]
                new_embeddings = self._provider.embed(uncached_texts)
                
                for idx, embedding in zip(uncached_indices, new_embeddings):
                    embeddings[idx] = embedding
                    self._cache[hash(texts[idx])] = embedding
            
            return embeddings
        
        return self._provider.embed(texts)
    
    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a search query.
        Queries are not cached as they're typically unique.
        """
        return self._provider.embed_query(query)
    
    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        return self._provider.dimension
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self._cache.clear()
