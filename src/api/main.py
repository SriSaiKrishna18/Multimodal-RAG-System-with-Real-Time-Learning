"""
FastAPI Application for the Multimodal RAG System.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from .routes import router
from ..config import settings
from .. import __version__


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    print(f"🚀 Starting Multimodal RAG System v{__version__}")
    print(f"📝 LLM Provider: {settings.llm_provider}")
    print(f"🔢 Embedding Provider: {settings.embedding_provider}")
    
    # Create data directory
    Path("./data").mkdir(exist_ok=True)
    
    yield
    
    # Shutdown
    print("👋 Shutting down RAG System")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    
    app = FastAPI(
        title="Multimodal RAG System",
        description="""
# Production-Grade Multimodal RAG System

A comprehensive Retrieval-Augmented Generation system with:

- **Hybrid Search**: Combines dense embeddings with BM25 sparse retrieval
- **Multimodal Support**: Handles text, code, PDFs, and images
- **Real-time Learning**: Continuous feedback integration
- **Low Latency**: Optimized for <500ms p99 response times

## Quick Start

1. **Ingest Documents**: POST /api/ingest
2. **Query**: POST /api/query
3. **Get Stats**: GET /api/stats

Built with FastAPI, Qdrant, and Ollama.
        """,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include API routes
    app.include_router(router, prefix="/api")
    
    # Serve static files (web UI)
    web_dir = Path(__file__).parent.parent.parent / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")
        
        @app.get("/")
        async def serve_index():
            """Serve the web UI."""
            return FileResponse(web_dir / "index.html")
    else:
        @app.get("/")
        async def root():
            """Root endpoint."""
            return {
                "name": "Multimodal RAG System",
                "version": __version__,
                "docs": "/docs",
                "health": "/api/health",
            }
    
    return app


# Create application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
