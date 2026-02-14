"""
Caching utilities for RAG system performance optimization.
Includes embedding cache and query response cache.
"""

import hashlib
import time
from typing import Dict, List, Optional, Any
from collections import OrderedDict
from dataclasses import dataclass
import json


@dataclass
class CacheEntry:
    """Cache entry with value and metadata."""
    value: Any
    created_at: float
    hits: int = 0


class LRUCache:
    """Thread-safe LRU cache with TTL support."""
    
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
    
    def _make_key(self, *args, **kwargs) -> str:
        """Create cache key from arguments."""
        key_data = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True)
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        if key not in self._cache:
            self._misses += 1
            return None
        
        entry = self._cache[key]
        
        # Check TTL
        if time.time() - entry.created_at > self.ttl_seconds:
            del self._cache[key]
            self._misses += 1
            return None
        
        # Move to end (most recently used)
        self._cache.move_to_end(key)
        entry.hits += 1
        self._hits += 1
        
        return entry.value
    
    def set(self, key: str, value: Any) -> None:
        """Set value in cache."""
        # Evict oldest if at capacity
        while len(self._cache) >= self.max_size:
            self._cache.popitem(last=False)
        
        self._cache[key] = CacheEntry(
            value=value,
            created_at=time.time()
        )
    
    def clear(self) -> None:
        """Clear all cache entries."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0
    
    @property
    def stats(self) -> Dict:
        """Get cache statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 3)
        }


class EmbeddingCache:
    """Specialized cache for embeddings."""
    
    def __init__(self, max_size: int = 1000):
        self._cache = LRUCache(max_size=max_size, ttl_seconds=86400)  # 24h TTL
    
    def _text_key(self, text: str) -> str:
        """Create key from text."""
        return hashlib.md5(text.encode()).hexdigest()
    
    def get(self, text: str) -> Optional[List[float]]:
        """Get embedding for text."""
        key = self._text_key(text)
        return self._cache.get(key)
    
    def set(self, text: str, embedding: List[float]) -> None:
        """Cache embedding for text."""
        key = self._text_key(text)
        self._cache.set(key, embedding)
    
    def get_many(self, texts: List[str]) -> Dict[str, Optional[List[float]]]:
        """Get embeddings for multiple texts."""
        return {text: self.get(text) for text in texts}
    
    def set_many(self, text_embeddings: Dict[str, List[float]]) -> None:
        """Cache multiple embeddings."""
        for text, embedding in text_embeddings.items():
            self.set(text, embedding)
    
    @property
    def stats(self) -> Dict:
        return self._cache.stats


class QueryCache:
    """Cache for query responses."""
    
    def __init__(self, max_size: int = 100, ttl_seconds: int = 3600):
        self._cache = LRUCache(max_size=max_size, ttl_seconds=ttl_seconds)
    
    def _query_key(self, query: str, top_k: int) -> str:
        """Create key from query parameters."""
        key_data = f"{query.lower().strip()}:{top_k}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def get(self, query: str, top_k: int = 5) -> Optional[Dict]:
        """Get cached response."""
        key = self._query_key(query, top_k)
        return self._cache.get(key)
    
    def set(self, query: str, top_k: int, response: Dict) -> None:
        """Cache query response."""
        key = self._query_key(query, top_k)
        self._cache.set(key, response)
    
    @property
    def stats(self) -> Dict:
        return self._cache.stats


# Global cache instances
_embedding_cache: Optional[EmbeddingCache] = None
_query_cache: Optional[QueryCache] = None


def get_embedding_cache(max_size: int = 1000) -> EmbeddingCache:
    """Get or create global embedding cache."""
    global _embedding_cache
    if _embedding_cache is None:
        _embedding_cache = EmbeddingCache(max_size=max_size)
    return _embedding_cache


def get_query_cache(max_size: int = 100, ttl_seconds: int = 3600) -> QueryCache:
    """Get or create global query cache."""
    global _query_cache
    if _query_cache is None:
        _query_cache = QueryCache(max_size=max_size, ttl_seconds=ttl_seconds)
    return _query_cache
