import uuid
import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from loguru import logger

from api.schemas import (
    QueryRequest, QueryResponse, ChunkInfo,
    UploadResponse, DeleteResponse, DocumentInfo,
    AgentQueryRequest, AgentQueryResponse,
    HistoryEntry, DeleteHistoryResponse,
    ReportRequest, ReportResponse,
)
from services.pdf_processor import process_pdf
from services.chunker import create_chunks
from services.vector_store import add_chunks, delete_document, list_documents, get_collection_stats
from services.retriever import retrieve
from services.llm import generate_answer
from services.agent import run_agent
from services.reporter import generate_pdf_report
from services.logger import (
    log_query, log_document,
    get_all_history, get_system_metrics,
    delete_history_entry
)
from core.config import get_settings

router = APIRouter()
settings = get_settings()
_document_registry: dict[str, dict] = {}


# ══════════════════════════════════════════════════════════════
# DOCUMENT ENDPOINTS
# ══════════════════════════════════════════════════════════════

@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and index a PDF document."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    if file.size and file.size > 50 * 1024 * 1024:
        raise HTTPException(400, "File too large. Max 50MB.")

    doc_id = str(uuid.uuid4())
    logger.info(f"Uploading: {file.filename} (id={doc_id})")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        pdf_content = process_pdf(tmp_path, file.filename)
        chunks = create_chunks(
            doc_id=doc_id,
            source=file.filename,
            pages=pdf_content.pages,
            metadata=pdf_content.metadata
        )

        if not chunks:
            raise HTTPException(422, "Could not extract text from this PDF.")

        stored_count = add_chunks(doc_id, chunks)

        _document_registry[doc_id] = {
            "doc_id": doc_id,
            "filename": file.filename,
            "total_pages": pdf_content.total_pages,
            "total_chunks": stored_count,
            "extraction_quality": pdf_content.extraction_quality,
            "file_size": len(content),
            "metadata": pdf_content.metadata
        }

        log_document(
            doc_id=doc_id,
            filename=file.filename,
            total_pages=pdf_content.total_pages,
            total_chunks=stored_count,
            extraction_quality=pdf_content.extraction_quality,
            file_size=len(content)
        )

        return UploadResponse(
            success=True,
            doc_id=doc_id,
            filename=file.filename,
            total_pages=pdf_content.total_pages,
            total_chunks=stored_count,
            extraction_quality=pdf_content.extraction_quality,
            message=f"Indexed {stored_count} chunks from {pdf_content.total_pages} pages"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(500, f"Processing failed: {str(e)}")
    finally:
        os.unlink(tmp_path)


@router.get("/documents", response_model=list[DocumentInfo])
async def get_documents():
    """List all indexed documents."""
    return [DocumentInfo(**info) for info in _document_registry.values()]


@router.delete("/documents/{doc_id}", response_model=DeleteResponse)
async def delete_doc(doc_id: str):
    """Delete a document and all its chunks."""
    if doc_id not in _document_registry:
        raise HTTPException(404, f"Document {doc_id} not found")
    deleted_count = delete_document(doc_id)
    del _document_registry[doc_id]
    return DeleteResponse(success=True, doc_id=doc_id, chunks_deleted=deleted_count)


# ══════════════════════════════════════════════════════════════
# BASIC QUERY ENDPOINT
# ══════════════════════════════════════════════════════════════

@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Basic RAG query without agent."""
    if not request.query.strip():
        raise HTTPException(400, "Query cannot be empty")

    chunks = retrieve(
        query=request.query,
        top_k=request.top_k,
        doc_ids=request.doc_ids
    )

    if not chunks:
        return QueryResponse(
            answer="No relevant documents found. Please upload documents first.",
            model=settings.ollama_model,
            tokens_used=0,
            chunks_used=0,
            sources=[],
            retrieved_chunks=[],
            query=request.query
        )

    llm_response = generate_answer(
        query=request.query,
        chunks=chunks,
        conversation_history=request.conversation_history
    )

    return QueryResponse(
        answer=llm_response.answer,
        model=llm_response.model,
        tokens_used=llm_response.tokens_used,
        chunks_used=llm_response.chunks_used,
        sources=llm_response.sources,
        retrieved_chunks=[
            ChunkInfo(
                text=c.text,
                source=c.source,
                page_num=c.page_num,
                vector_score=c.vector_score,
                bm25_score=c.bm25_score,
                final_score=c.final_score,
                is_table=c.is_table
            ) for c in chunks
        ],
        query=request.query
    )


# ══════════════════════════════════════════════════════════════
# AGENT ENDPOINT
# ══════════════════════════════════════════════════════════════

@router.post("/agent/query", response_model=AgentQueryResponse)
async def agent_query(request: AgentQueryRequest):
    """Agent-powered query with tool calling."""
    if not request.query.strip():
        raise HTTPException(400, "Query cannot be empty")

    logger.info(f"Agent query: {request.query[:80]}")

    try:
        agent_response = run_agent(
            query=request.query,
            doc_ids=request.doc_ids,
            conversation_history=request.conversation_history
        )

        tool_outputs_serializable = {}
        for k, v in agent_response.tool_outputs.items():
            tool_outputs_serializable[k] = {
                "tool": v.get("tool", k),
                "success": v.get("success", False),
                "result": str(v.get("result", ""))[:500]
            }

        log_id = log_query(
            query_text=request.query,
            answer_text=agent_response.answer,
            documents_used=agent_response.sources,
            tools_used=agent_response.tools_used,
            tool_outputs=tool_outputs_serializable,
            agent_reasoning=agent_response.agent_reasoning,
            retrieval_score=agent_response.retrieval_score,
            response_time=agent_response.response_time,
            tokens_used=agent_response.tokens_used,
            model_used=agent_response.model
        )

        return AgentQueryResponse(
            answer=agent_response.answer,
            tools_used=agent_response.tools_used,
            tool_outputs=tool_outputs_serializable,
            agent_reasoning=agent_response.agent_reasoning,
            retrieval_score=agent_response.retrieval_score,
            response_time=agent_response.response_time,
            tokens_used=agent_response.tokens_used,
            model=agent_response.model,
            sources=agent_response.sources,
            query=request.query,
            log_id=log_id
        )

    except Exception as e:
        logger.error(f"Agent query failed: {e}")
        raise HTTPException(500, f"Agent failed: {str(e)}")


# ══════════════════════════════════════════════════════════════
# HISTORY ENDPOINTS
# ══════════════════════════════════════════════════════════════

@router.get("/history", response_model=list[HistoryEntry])
async def get_history():
    """Get all query history from database."""
    return get_all_history()


@router.delete("/history/{entry_id}", response_model=DeleteHistoryResponse)
async def delete_history(entry_id: int):
    """Delete a specific history entry."""
    success = delete_history_entry(entry_id)
    if not success:
        raise HTTPException(404, f"History entry {entry_id} not found")
    return DeleteHistoryResponse(success=True, id=entry_id)


# ══════════════════════════════════════════════════════════════
# REPORT ENDPOINTS
# ══════════════════════════════════════════════════════════════

@router.post("/report/generate", response_model=ReportResponse)
async def generate_report(request: ReportRequest):
    """Generate a downloadable PDF report."""
    try:
        filename = generate_pdf_report(
            query=request.query,
            answer=request.answer,
            tools_used=request.tools_used,
            sources=request.sources,
            agent_reasoning=request.agent_reasoning,
            retrieval_score=request.retrieval_score,
            response_time=request.response_time,
            model_used=request.model_used
        )
        return ReportResponse(
            success=True,
            filename=filename,
            message="Report generated successfully"
        )
    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        raise HTTPException(500, f"Report generation failed: {str(e)}")


@router.get("/report/download/{filename:path}")
async def download_report(filename: str):
    """Download a generated PDF report."""
    if not os.path.exists(filename):
        raise HTTPException(404, "Report not found")
    return FileResponse(
        path=filename,
        media_type="application/pdf",
        filename=os.path.basename(filename)
    )


# ══════════════════════════════════════════════════════════════
# STATS & HEALTH ENDPOINTS
# ══════════════════════════════════════════════════════════════

@router.get("/stats")
async def get_stats():
    """Get system statistics including MLflow metrics."""
    try:
        from services.llm import check_ollama_running, check_model_available
        db_stats = get_collection_stats()
        
        try:
            ollama_ok = check_ollama_running()
        except:
            ollama_ok = False
            
        try:
            model_ok = check_model_available(settings.ollama_model) if ollama_ok else False
        except:
            model_ok = False

        if not ollama_ok:
            ollama_status = "Not running — run: ollama serve"
        elif not model_ok:
            ollama_status = f"Model missing — run: ollama pull {settings.ollama_model}"
        else:
            ollama_status = f"Ready ({settings.ollama_model})"

        try:
            system_metrics = get_system_metrics()
        except:
            system_metrics = {
                "total_queries": 0,
                "avg_response_time": 0,
                "avg_retrieval_score": 0,
                "avg_tokens_used": 0,
                "total_documents": 0,
                "most_used_tools": []
            }

        return {
            "total_documents": len(_document_registry),
            "total_chunks": db_stats.get("total_chunks", 0),
            "embedding_model": settings.embedding_model,
            "llm_model": settings.ollama_model,
            "ollama_status": ollama_status,
            "vector_db": "ChromaDB",
            "system_metrics": system_metrics,
            "available_tools": [
                "DocumentRetrievalTool",
                "SummarizationTool",
                "StructuredExtractionTool",
                "ReportGenerationTool"
            ]
        }
    except Exception as e:
        logger.error(f"Stats error: {e}")
        return {
            "total_documents": 0,
            "total_chunks": 0,
            "embedding_model": settings.embedding_model,
            "llm_model": settings.ollama_model,
            "ollama_status": "Unknown",
            "vector_db": "ChromaDB",
            "system_metrics": {
                "total_queries": 0,
                "avg_response_time": 0,
                "avg_retrieval_score": 0,
                "avg_tokens_used": 0,
                "total_documents": 0,
                "most_used_tools": []
            },
            "available_tools": [
                "DocumentRetrievalTool",
                "SummarizationTool",
                "StructuredExtractionTool",
                "ReportGenerationTool"
            ]
        }