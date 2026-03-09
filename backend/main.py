"""
Enterprise RAG LLM — FastAPI Backend Entry Point
Now with Agent Layer, Tool Calling, SQLite Logging and MLflow
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from loguru import logger
import sys

from core.config import get_settings
from core.database import get_chroma_client
from api.routes import router
from database.models import init_db

logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}",
    level="DEBUG"
)

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ────────────────────────────────────────────────
    logger.info("Starting Enterprise RAG API...")
    logger.info(f"Embedding : {settings.embedding_model}")
    logger.info(f"LLM       : Ollama/{settings.ollama_model}")
    logger.info(f"Vector DB : ChromaDB -> {settings.chroma_db_path}")
    logger.info(f"Agent     : LangGraph Tool-Calling Agent")
    logger.info(f"Logging   : SQLite + MLflow")

    # Initialize ChromaDB
    get_chroma_client()

    # Initialize SQLite database
    logger.info("Initializing SQLite database...")
    init_db()
    logger.success("SQLite database ready")

    # Pre-load embedding model
    from services.embedder import get_model
    get_model()

    # Create reports directory
    import os
    os.makedirs("reports", exist_ok=True)

    logger.success("All systems ready!")
    logger.info("Available tools:")
    logger.info("  1. DocumentRetrievalTool")
    logger.info("  2. SummarizationTool")
    logger.info("  3. StructuredExtractionTool")
    logger.info("  4. ReportGenerationTool")

    yield

    # ── Shutdown ───────────────────────────────────────────────
    logger.info("Shutting down...")


app = FastAPI(
    title="Enterprise RAG Intelligence Platform",
    description="""
    Agentic Enterprise Knowledge Intelligence Platform
    with Tool-Augmented RAG and MLOps

    Features:
    - PDF ingestion with triple-engine extraction
    - Hybrid BM25 + Vector semantic search
    - Agent layer with dynamic tool selection
    - 4 specialized tools (Retrieval, Summarization, Extraction, Report)
    - SQLite query logging
    - MLflow experiment tracking
    - Downloadable PDF reports
    """,
    version="2.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(router, prefix="/api")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
        log_level="info"
    )