"""
Tool Layer — 4 tools the agent can dynamically call:
1. DocumentRetrievalTool    — searches vector DB for relevant chunks
2. SummarizationTool        — summarizes entire document or topic
3. StructuredExtractionTool — extracts specific data like dates, names, numbers
4. ReportGenerationTool     — prepares structured report content
"""
import json
from loguru import logger
from services.retriever import retrieve
from services.llm import generate_answer
from services.retriever import RetrievedChunk
import httpx
from core.config import get_settings

settings = get_settings()


def call_ollama(prompt: str, system: str = "") -> str:
    """Direct Ollama call for tools."""
    try:
        response = httpx.post(
            f"{settings.ollama_base_url}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": f"{system}\n\n{prompt}" if system else prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 1024,
                }
            },
            timeout=600.0
        )
        response.raise_for_status()
        return response.json().get("response", "")
    except Exception as e:
        logger.error(f"Ollama call failed: {e}")
        return f"Tool error: {str(e)}"


# ── Tool 1: Document Retrieval ─────────────────────────────────
def document_retrieval_tool(query: str, doc_ids: list[str] = None) -> dict:
    """
    Searches the vector database and returns
    the most relevant chunks for a given query.
    """
    logger.info(f"[Tool 1] DocumentRetrievalTool running for: {query[:60]}")

    chunks = retrieve(query=query, doc_ids=doc_ids)

    if not chunks:
        return {
            "tool": "DocumentRetrievalTool",
            "success": False,
            "result": "No relevant chunks found in knowledge base.",
            "chunks": []
        }

    results = []
    for c in chunks:
        results.append({
            "text": c.text,
            "source": c.source,
            "page": c.page_num,
            "score": c.vector_score
        })

    logger.success(f"[Tool 1] Retrieved {len(chunks)} chunks")

    return {
        "tool": "DocumentRetrievalTool",
        "success": True,
        "result": f"Found {len(chunks)} relevant sections",
        "chunks": results
    }


# ── Tool 2: Summarization ──────────────────────────────────────
def summarization_tool(query: str, doc_ids: list[str] = None) -> dict:
    """
    Retrieves document content and generates
    a clean structured summary.
    """
    logger.info(f"[Tool 2] SummarizationTool running for: {query[:60]}")

    chunks = retrieve(query=query, doc_ids=doc_ids)

    if not chunks:
        return {
            "tool": "SummarizationTool",
            "success": False,
            "result": "No content found to summarize."
        }

    context = "\n\n".join([f"[{c.source} p.{c.page_num}]: {c.text}" for c in chunks])

    prompt = f"""You are a document summarization expert.

Summarize the following document content clearly and concisely.
Use bullet points for key points.
Include the most important facts, numbers, and decisions.

CONTENT:
{context}

SUMMARIZE THIS CONTENT:"""

    summary = call_ollama(prompt)

    logger.success(f"[Tool 2] Summary generated: {len(summary)} chars")

    return {
        "tool": "SummarizationTool",
        "success": True,
        "result": summary,
        "sources": list({f"{c.source} p.{c.page_num}" for c in chunks})
    }


# ── Tool 3: Structured Extraction ─────────────────────────────
def structured_extraction_tool(query: str, doc_ids: list[str] = None) -> dict:
    """
    Extracts structured data like names, dates,
    numbers, policies, and key entities from documents.
    """
    logger.info(f"[Tool 3] StructuredExtractionTool running for: {query[:60]}")

    chunks = retrieve(query=query, doc_ids=doc_ids)

    if not chunks:
        return {
            "tool": "StructuredExtractionTool",
            "success": False,
            "result": "No content found for extraction."
        }

    context = "\n\n".join([f"[{c.source} p.{c.page_num}]: {c.text}" for c in chunks])

    prompt = f"""You are a data extraction expert.

Extract all structured information from the content below.
Format your response as:

DATES & DEADLINES:
- [list any dates found]

NAMES & PEOPLE:
- [list any names found]

NUMBERS & AMOUNTS:
- [list any numbers, percentages, amounts]

POLICIES & RULES:
- [list any rules or policies]

KEY DECISIONS:
- [list any decisions or conclusions]

CONTENT:
{context}

EXTRACT STRUCTURED DATA:"""

    extraction = call_ollama(prompt)

    logger.success(f"[Tool 3] Extraction completed: {len(extraction)} chars")

    return {
        "tool": "StructuredExtractionTool",
        "success": True,
        "result": extraction,
        "sources": list({f"{c.source} p.{c.page_num}" for c in chunks})
    }


# ── Tool 4: Report Generation ──────────────────────────────────
def report_generation_tool(query: str, doc_ids: list[str] = None) -> dict:
    """
    Generates a professional structured report
    based on document content and user query.
    """
    logger.info(f"[Tool 4] ReportGenerationTool running for: {query[:60]}")

    chunks = retrieve(query=query, doc_ids=doc_ids)

    if not chunks:
        return {
            "tool": "ReportGenerationTool",
            "success": False,
            "result": "No content found for report generation."
        }

    context = "\n\n".join([f"[{c.source} p.{c.page_num}]: {c.text}" for c in chunks])
    sources = list({f"{c.source} (Page {c.page_num})" for c in chunks})

    prompt = f"""You are a professional report writer.

Generate a formal business report based on the following content and query.

QUERY: {query}

CONTENT:
{context}

Write the report in this exact format:

EXECUTIVE SUMMARY:
[2-3 sentence overview]

KEY FINDINGS:
[bullet points of main findings]

DETAILED ANALYSIS:
[detailed explanation]

RECOMMENDATIONS:
[actionable recommendations]

SOURCES REFERENCED:
{chr(10).join(sources)}

GENERATE REPORT:"""

    report_content = call_ollama(prompt)

    logger.success(f"[Tool 4] Report generated: {len(report_content)} chars")

    return {
        "tool": "ReportGenerationTool",
        "success": True,
        "result": report_content,
        "sources": sources,
        "report_content": report_content
    }


# ── Tool Registry ──────────────────────────────────────────────
TOOLS = {
    "document_retrieval": {
        "name": "DocumentRetrievalTool",
        "description": "Searches knowledge base for relevant document sections",
        "function": document_retrieval_tool
    },
    "summarization": {
        "name": "SummarizationTool",
        "description": "Summarizes document content into key points",
        "function": summarization_tool
    },
    "structured_extraction": {
        "name": "StructuredExtractionTool",
        "description": "Extracts structured data like dates, names, numbers, policies",
        "function": structured_extraction_tool
    },
    "report_generation": {
        "name": "ReportGenerationTool",
        "description": "Generates professional structured reports from documents",
        "function": report_generation_tool
    }
}


def get_available_tools() -> list[dict]:
    """Returns list of all available tools."""
    return [
        {"key": k, "name": v["name"], "description": v["description"]}
        for k, v in TOOLS.items()
    ]


def execute_tool(tool_key: str, query: str, doc_ids: list[str] = None) -> dict:
    """Execute a specific tool by key."""
    if tool_key not in TOOLS:
        return {"tool": tool_key, "success": False, "result": f"Tool '{tool_key}' not found"}
    return TOOLS[tool_key]["function"](query, doc_ids)