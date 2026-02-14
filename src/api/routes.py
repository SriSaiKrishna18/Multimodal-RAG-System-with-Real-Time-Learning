"""
API Routes for the RAG system - Optimized Version.
"""

import time
import uuid
from datetime import datetime
from typing import Optional, Dict, Set
from pathlib import Path
import json
import tempfile

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse

from .models import (
    QueryRequest,
    QueryResponse,
    SourceCitation,
    IngestRequest,
    IngestResponse,
    FeedbackRequest,
    FeedbackResponse,
    SystemStats,
    HealthResponse,
)
from ..retrieval import HybridRetriever, QueryProcessor
from ..generation import LLMClient, ContextBuilder, RAGPrompts
from ..ingestion import DocumentParser, TextChunker, MetadataExtractor
from ..indexing import EmbeddingService, VectorStore, HybridIndex
from ..config import settings
from .. import __version__

router = APIRouter()

# Global components and tracking
_components = {}
_document_registry: Dict[str, dict] = {}  # Track uploaded documents


def get_components():
    """Get or initialize global components with caching."""
    if not _components:
        print("🔄 Initializing components (first request may be slow)...")
        init_start = time.time()
        
        # Initialize embedding service (loads model - this is slow)
        print("   Loading embedding model...")
        embedding_service = EmbeddingService()
        
        # Initialize vector store
        print("   Initializing vector store...")
        vector_store = VectorStore(
            embedding_dimension=embedding_service.dimension
        )
        vector_store.initialize()
        
        # Initialize hybrid index
        hybrid_index = HybridIndex(
            vector_store=vector_store,
            embedding_service=embedding_service,
        )
        
        # Initialize retriever
        retriever = HybridRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
            hybrid_index=hybrid_index,
        )
        
        # Initialize LLM client
        llm_client = LLMClient()
        
        # Other components
        context_builder = ContextBuilder()
        query_processor = QueryProcessor()
        document_parser = DocumentParser()
        chunker = TextChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        metadata_extractor = MetadataExtractor()
        
        _components.update({
            "embedding_service": embedding_service,
            "vector_store": vector_store,
            "hybrid_index": hybrid_index,
            "retriever": retriever,
            "llm_client": llm_client,
            "context_builder": context_builder,
            "query_processor": query_processor,
            "document_parser": document_parser,
            "chunker": chunker,
            "metadata_extractor": metadata_extractor,
            "start_time": time.time(),
            "query_count": 0,
            "total_query_time": 0,
            "total_retrieval_time": 0,
            "total_generation_time": 0,
        })
        
        print(f"✅ Components initialized in {time.time() - init_start:.1f}s")
    
    return _components


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check system health and component availability."""
    components = get_components()
    
    # Check LLM availability
    try:
        llm_available = await components["llm_client"].check_health()
    except Exception:
        llm_available = False
    
    # Check vector store - just verify component exists and is accessible
    try:
        vector_store = components.get("vector_store")
        # Just check that the client can be accessed
        if vector_store and hasattr(vector_store, '_get_client'):
            vector_store._get_client()
            vector_store_available = True
        else:
            vector_store_available = vector_store is not None
    except Exception:
        vector_store_available = False
    
    # Determine overall status - LLM is more important for user experience
    if llm_available and vector_store_available:
        status = "healthy"
    elif llm_available:
        status = "degraded"  # Can still answer but with limitations
    else:
        status = "unhealthy"
    
    return HealthResponse(
        status=status,
        version=__version__,
        llm_available=llm_available,
        vector_store_available=vector_store_available,
        timestamp=datetime.utcnow(),
    )



@router.post("/query", response_model=QueryResponse, tags=["Query"])
async def query(request: QueryRequest):
    """Process a RAG query and return an answer with sources."""
    from ..indexing.cache import get_query_cache
    
    total_start = time.time()
    components = get_components()
    
    # Check cache first
    cache = get_query_cache()
    cached = cache.get(request.query, request.top_k)
    if cached and settings.enable_query_cache:
        cached["from_cache"] = True
        cached["total_time_ms"] = (time.time() - total_start) * 1000
        return QueryResponse(**cached)
    
    retriever = components["retriever"]
    llm_client = components["llm_client"]
    context_builder = components["context_builder"]
    
    # Retrieval phase - use config settings
    retrieval_start = time.time()
    retrieval_response = retriever.retrieve(
        query=request.query,
        top_k=min(request.top_k, settings.top_k_retrieval),  # Cap at config limit
        filters=request.filters,
    )
    retrieval_time = (time.time() - retrieval_start) * 1000
    
    # Limit results to max_context_chunks for faster LLM processing
    limited_results = retrieval_response.results[:settings.max_context_chunks]
    
    # Build context with limited results
    context = context_builder.build_context(limited_results)
    
    # Generate response
    generation_start = time.time()
    
    if not context.context_text:
        answer = f"I couldn't find any relevant documents for your query: \"{request.query}\"\n\nPlease try:\n• Uploading relevant documents first\n• Rephrasing your question\n• Using different keywords"
    else:
        prompt = context_builder.format_for_prompt(context, request.query)
        try:
            answer = await llm_client.generate(
                prompt=prompt,
                system_prompt=RAGPrompts.SYSTEM_PROMPT,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,  # Use config
            )
        except Exception as e:
            # Log the actual error for debugging
            import traceback
            print(f"⚠️ LLM generation failed: {type(e).__name__}: {str(e)}")
            print(traceback.format_exc())
            
            # Smart fallback - summarize what we found
            answer = generate_fallback_answer(request.query, retrieval_response.results)
    
    generation_time = (time.time() - generation_start) * 1000
    total_time = (time.time() - total_start) * 1000
    
    # Update stats
    components["query_count"] += 1
    components["total_query_time"] += total_time
    components["total_retrieval_time"] += retrieval_time
    components["total_generation_time"] += generation_time
    
    # Format sources
    sources = []
    if request.include_sources:
        for src in context.sources:
            sources.append(SourceCitation(
                index=src["index"],
                document_id=src["document_id"],
                document_title=src["document_title"],
                chunk_index=src["chunk_index"],
                score=src["score"],
                preview=src["preview"],
            ))
    
    response_data = {
        "query": request.query,
        "answer": answer,
        "sources": sources,
        "retrieval_time_ms": retrieval_time,
        "generation_time_ms": generation_time,
        "total_time_ms": total_time,
    }
    
    # Cache the response
    if settings.enable_query_cache:
        cache.set(request.query, request.top_k, response_data)
    
    return QueryResponse(**response_data)


def generate_fallback_answer(query: str, results) -> str:
    """Generate a useful answer without LLM by analyzing retrieved content."""
    if not results:
        return "No relevant documents found. Please upload documents first."
    
    # Extract key info from results
    docs_found = []
    for r in results[:3]:
        title = r.document_title or "Untitled"
        # Get first meaningful sentence
        content = r.content.strip()
        lines = [l.strip() for l in content.split('\n') if l.strip() and len(l.strip()) > 20]
        preview = lines[0] if lines else content[:200]
        docs_found.append({"title": title, "preview": preview[:300], "score": r.score})
    
    # Build a helpful response
    answer = f"**📚 Found {len(results)} relevant document(s) for: \"{query}\"**\n\n"
    answer += "_(LLM not available - showing retrieved content)_\n\n"
    
    for i, doc in enumerate(docs_found, 1):
        score_pct = int(doc['score'] * 100)
        answer += f"### {i}. {doc['title']} ({score_pct}% match)\n"
        answer += f"> {doc['preview']}\n\n"
    
    answer += "\n---\n💡 **To get AI-generated answers:** Install Ollama and run `ollama pull llama3.2`"
    
    return answer


@router.post("/query/stream", tags=["Query"])
async def query_stream(request: QueryRequest):
    """Stream a RAG query response."""
    components = get_components()
    
    retriever = components["retriever"]
    llm_client = components["llm_client"]
    context_builder = components["context_builder"]
    
    retrieval_response = retriever.retrieve(
        query=request.query,
        top_k=request.top_k,
        filters=request.filters,
    )
    context = context_builder.build_context(retrieval_response.results)
    
    async def generate_stream():
        if not context.context_text:
            yield "No relevant documents found. Please upload documents first."
            return
        
        prompt = context_builder.format_for_prompt(context, request.query)
        
        try:
            async for chunk in llm_client.generate_stream(
                prompt=prompt,
                system_prompt=RAGPrompts.SYSTEM_PROMPT,
                temperature=0.7,
            ):
                yield chunk
        except Exception:
            yield generate_fallback_answer(request.query, retrieval_response.results)
    
    return StreamingResponse(generate_stream(), media_type="text/plain")


@router.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_document(request: IngestRequest):
    """Ingest a document into the RAG system."""
    start_time = time.time()
    components = get_components()
    
    document_parser = components["document_parser"]
    chunker = components["chunker"]
    metadata_extractor = components["metadata_extractor"]
    retriever = components["retriever"]
    
    doc_id = str(uuid.uuid4())[:8]
    
    if request.content:
        content = request.content
        title = request.title or f"Document {doc_id}"
        file_type = "text"
    elif request.file_path:
        parsed = document_parser.parse(request.file_path)
        content = parsed.content
        title = request.title or parsed.title
        file_type = parsed.file_type
    else:
        raise HTTPException(400, "Either content or file_path is required")
    
    metadata = metadata_extractor.extract(content)
    chunks = chunker.chunk(content, doc_id, file_type)
    
    ids = [chunk.id for chunk in chunks]
    contents = [chunk.content for chunk in chunks]
    metadatas = [
        {
            "document_id": doc_id,
            "document_title": title,
            "chunk_index": chunk.chunk_index,
            "file_type": file_type,
            **(request.metadata or {}),
            **chunk.metadata,
        }
        for chunk in chunks
    ]
    
    retriever.index_documents(ids, contents, metadatas)
    
    # Track document
    _document_registry[doc_id] = {
        "title": title,
        "chunks": len(chunks),
        "file_type": file_type,
        "uploaded_at": datetime.utcnow().isoformat(),
    }
    
    processing_time = (time.time() - start_time) * 1000
    
    return IngestResponse(
        document_id=doc_id,
        title=title,
        chunks_created=len(chunks),
        processing_time_ms=processing_time,
        status="success",
    )


@router.post("/ingest/file", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_file(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    metadata: Optional[str] = Form(None),
):
    """Ingest a file upload into the RAG system."""
    start_time = time.time()
    components = get_components()
    
    document_parser = components["document_parser"]
    chunker = components["chunker"]
    metadata_extractor = components["metadata_extractor"]
    retriever = components["retriever"]
    
    # Save uploaded file temporarily
    suffix = Path(file.filename).suffix if file.filename else ".txt"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        parsed = document_parser.parse(tmp_path)
        
        doc_id = str(uuid.uuid4())[:8]
        doc_title = title or parsed.title or file.filename or f"Document {doc_id}"
        
        doc_metadata = metadata_extractor.extract(parsed.content)
        
        chunks = chunker.chunk(
            parsed.content,
            doc_id,
            parsed.file_type,
            parsed.metadata.get("language"),
        )
        
        extra_meta = {}
        if metadata:
            try:
                extra_meta = json.loads(metadata)
            except json.JSONDecodeError:
                pass
        
        ids = [chunk.id for chunk in chunks]
        contents = [chunk.content for chunk in chunks]
        metadatas = [
            {
                "document_id": doc_id,
                "document_title": doc_title,
                "chunk_index": chunk.chunk_index,
                "file_type": parsed.file_type,
                "original_filename": file.filename,
                **extra_meta,
                **chunk.metadata,
            }
            for chunk in chunks
        ]
        
        retriever.index_documents(ids, contents, metadatas)
        
        # Track document
        _document_registry[doc_id] = {
            "title": doc_title,
            "filename": file.filename,
            "chunks": len(chunks),
            "file_type": parsed.file_type,
            "uploaded_at": datetime.utcnow().isoformat(),
        }
        
        processing_time = (time.time() - start_time) * 1000
        
        return IngestResponse(
            document_id=doc_id,
            title=doc_title,
            chunks_created=len(chunks),
            processing_time_ms=processing_time,
            status="success",
        )
    
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.post("/feedback", response_model=FeedbackResponse, tags=["Feedback"])
async def submit_feedback(request: FeedbackRequest):
    """Submit user feedback on a query response."""
    feedback_id = str(uuid.uuid4())[:8]
    
    return FeedbackResponse(
        feedback_id=feedback_id,
        message="Feedback received. Thank you!",
        timestamp=datetime.utcnow(),
    )


@router.get("/stats", response_model=SystemStats, tags=["System"])
async def get_stats():
    """Get system statistics and metrics."""
    components = get_components()
    
    # Get vector store stats
    try:
        vs_stats = components["vector_store"].get_stats()
        total_chunks = vs_stats.get("points_count", 0) or 0
    except Exception:
        total_chunks = 0
    
    # Count documents from registry
    total_documents = len(_document_registry)
    
    query_count = components["query_count"]
    
    return SystemStats(
        total_documents=total_documents,
        total_chunks=total_chunks,
        total_queries=query_count,
        avg_query_time_ms=(
            components["total_query_time"] / query_count 
            if query_count > 0 else 0
        ),
        avg_retrieval_time_ms=(
            components["total_retrieval_time"] / query_count 
            if query_count > 0 else 0
        ),
        avg_generation_time_ms=(
            components["total_generation_time"] / query_count 
            if query_count > 0 else 0
        ),
        uptime_seconds=time.time() - components["start_time"],
    )


@router.get("/documents", tags=["Documents"])
async def list_documents():
    """List all uploaded documents."""
    return {
        "documents": [
            {"id": doc_id, **info}
            for doc_id, info in _document_registry.items()
        ],
        "count": len(_document_registry),
    }


@router.delete("/documents/{document_id}", tags=["Documents"])
async def delete_document(document_id: str):
    """Delete a document and all its chunks."""
    components = get_components()
    
    if document_id not in _document_registry:
        raise HTTPException(404, "Document not found")
    
    try:
        components["vector_store"].delete_by_document(document_id)
        del _document_registry[document_id]
        return {"status": "deleted", "document_id": document_id}
    except Exception as e:
        raise HTTPException(500, f"Failed to delete document: {str(e)}")


@router.delete("/documents", tags=["Documents"])
async def clear_all_documents():
    """Clear all documents from the system."""
    components = get_components()
    
    try:
        components["retriever"].clear_index()
        _document_registry.clear()
        return {"status": "cleared", "message": "All documents deleted"}
    except Exception as e:
        raise HTTPException(500, f"Failed to clear documents: {str(e)}")
