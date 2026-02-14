"""
Vector Store implementation using Qdrant.
Supports both in-memory and persistent storage modes.
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    SearchRequest,
)

from ..config import settings


@dataclass
class SearchResult:
    """Represents a search result from vector store."""
    
    id: str
    score: float
    content: str
    metadata: Dict[str, Any]
    document_id: str
    chunk_index: int


class VectorStore:
    """
    Qdrant-based vector store for document embeddings.
    Supports in-memory mode for development and persistent mode for production.
    """
    
    def __init__(
        self,
        collection_name: Optional[str] = None,
        embedding_dimension: Optional[int] = None,
        use_memory: Optional[bool] = None,
    ):
        self.collection_name = collection_name or settings.qdrant_collection
        self.dimension = embedding_dimension or settings.embedding_dimension
        self.use_memory = use_memory if use_memory is not None else settings.use_qdrant_memory
        
        self._client: Optional[QdrantClient] = None
    
    def _get_client(self) -> QdrantClient:
        """Get or create Qdrant client."""
        if self._client is None:
            if self.use_memory:
                self._client = QdrantClient(":memory:")
            else:
                self._client = QdrantClient(
                    host=settings.qdrant_host,
                    port=settings.qdrant_port,
                )
        return self._client
    
    def initialize(self):
        """Initialize the vector store and create collection if needed."""
        client = self._get_client()
        
        # Check if collection exists
        collections = client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if self.collection_name not in collection_names:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.dimension,
                    distance=Distance.COSINE,
                )
            )
    
    def add_documents(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        contents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            ids: Document chunk IDs
            embeddings: Vector embeddings
            contents: Text content of chunks
            metadatas: Metadata for each chunk
            
        Returns:
            List of added IDs
        """
        client = self._get_client()
        
        points = []
        for i, (id_, embedding, content, metadata) in enumerate(
            zip(ids, embeddings, contents, metadatas)
        ):
            # Qdrant requires UUID or integer IDs
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, id_))
            
            payload = {
                "chunk_id": id_,
                "content": content,
                "document_id": metadata.get("document_id", ""),
                "chunk_index": metadata.get("chunk_index", i),
                **{k: v for k, v in metadata.items() 
                   if k not in ["document_id", "chunk_index"]}
            }
            
            points.append(PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload,
            ))
        
        # Upload in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )
        
        return ids
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            filter_conditions: Optional filters
            
        Returns:
            List of SearchResult objects
        """
        client = self._get_client()
        
        # Build filter if provided
        qdrant_filter = None
        if filter_conditions:
            conditions = []
            for key, value in filter_conditions.items():
                conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value),
                    )
                )
            qdrant_filter = Filter(must=conditions)
        
        # Use query_points for newer qdrant-client versions
        results = client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k,
            query_filter=qdrant_filter,
        )
        
        return [
            SearchResult(
                id=str(result.id),
                score=result.score,
                content=result.payload.get("content", ""),
                metadata={
                    k: v for k, v in result.payload.items()
                    if k not in ["content", "document_id", "chunk_index", "chunk_id"]
                },
                document_id=result.payload.get("document_id", ""),
                chunk_index=result.payload.get("chunk_index", 0),
            )
            for result in results.points
        ]
    
    def delete_by_document(self, document_id: str):
        """Delete all chunks for a document."""
        client = self._get_client()
        
        client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            )
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        client = self._get_client()
        
        info = client.get_collection(self.collection_name)
        
        return {
            "vectors_count": info.vectors_count,
            "indexed_vectors_count": info.indexed_vectors_count,
            "points_count": info.points_count,
            "status": info.status.name,
        }
    
    def clear(self):
        """Clear all documents from the collection."""
        client = self._get_client()
        
        # Delete and recreate collection
        client.delete_collection(self.collection_name)
        self.initialize()
