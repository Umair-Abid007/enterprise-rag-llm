from pydantic import BaseModel
from typing import Optional


# ── Existing schemas ───────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    doc_ids: Optional[list[str]] = None
    top_k: Optional[int] = None
    conversation_history: Optional[list[dict]] = None


class ChunkInfo(BaseModel):
    text: str
    source: str
    page_num: int
    vector_score: float
    bm25_score: float
    final_score: float
    is_table: bool


class QueryResponse(BaseModel):
    answer: str
    model: str
    tokens_used: int
    chunks_used: int
    sources: list[str]
    retrieved_chunks: list[ChunkInfo]
    query: str


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    total_pages: int
    total_chunks: int
    extraction_quality: str
    file_size: int
    metadata: dict


class UploadResponse(BaseModel):
    success: bool
    doc_id: str
    filename: str
    total_pages: int
    total_chunks: int
    extraction_quality: str
    message: str


class DeleteResponse(BaseModel):
    success: bool
    doc_id: str
    chunks_deleted: int


class StatsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    embedding_model: str
    llm_model: str
    ollama_status: str
    vector_db: str


# ── New Agent schemas ──────────────────────────────────────────

class AgentQueryRequest(BaseModel):
    query: str
    doc_ids: Optional[list[str]] = None
    conversation_history: Optional[list[dict]] = None


class ToolOutput(BaseModel):
    tool: str
    success: bool
    result: str
    sources: Optional[list[str]] = None


class AgentQueryResponse(BaseModel):
    answer: str
    tools_used: list[str]
    tool_outputs: dict
    agent_reasoning: str
    retrieval_score: float
    response_time: float
    tokens_used: int
    model: str
    sources: list[str]
    query: str
    log_id: int


# ── History schemas ────────────────────────────────────────────

class HistoryEntry(BaseModel):
    id: int
    query: str
    answer: str
    documents_used: Optional[str] = None
    tools_used: Optional[str] = None
    agent_reasoning: Optional[str] = None
    retrieval_score: Optional[float] = None
    response_time: Optional[float] = None
    tokens_used: Optional[int] = None
    model_used: Optional[str] = None
    timestamp: Optional[str] = None


class DeleteHistoryResponse(BaseModel):
    success: bool
    id: int


# ── Report schemas ─────────────────────────────────────────────

class ReportRequest(BaseModel):
    query: str
    answer: str
    tools_used: list[str]
    sources: list[str]
    agent_reasoning: str
    retrieval_score: float
    response_time: float
    model_used: str


class ReportResponse(BaseModel):
    success: bool
    filename: str
    message: str


# ── Metrics schemas ────────────────────────────────────────────

class SystemMetrics(BaseModel):
    total_queries: int
    avg_response_time: float
    avg_retrieval_score: float
    avg_tokens_used: float
    total_documents: int
    most_used_tools: list[dict]