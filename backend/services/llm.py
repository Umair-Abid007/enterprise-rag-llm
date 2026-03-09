"""
LLM Service — Ollama (100% LOCAL, zero cost, no API key)
"""
import httpx
from loguru import logger
from dataclasses import dataclass
from services.retriever import RetrievedChunk
from core.config import get_settings

settings = get_settings()

SYSTEM_PROMPT = """You are an enterprise AI assistant that answers questions from uploaded documents.
Rules:
1. Answer ONLY from the provided context
2. Cite sources as [Source: filename, Page X]
3. If context is insufficient say so clearly
4. Never make up information
"""

RAG_PROMPT_TEMPLATE = """## Context from knowledge base:

{context}

---

## Question:
{query}

Answer using ONLY the context above. Cite sources as [Source: filename, Page X]."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No relevant context found."
    parts = []
    for i, c in enumerate(chunks, 1):
        tag = " [TABLE]" if c.is_table else ""
        header = f"[Context {i}]{tag} | {c.source} — Page {c.page_num} (score: {c.vector_score:.2f})"
        parts.append(f"{header}\n{c.text}")
    return "\n\n---\n\n".join(parts)


@dataclass
class LLMResponse:
    answer: str
    model: str
    chunks_used: int
    sources: list[str]
    tokens_used: int = 0


def check_ollama_running() -> bool:
    try:
        response = httpx.get(
            f"{settings.ollama_base_url}/api/tags",
            timeout=5.0
        )
        return response.status_code == 200
    except Exception:
        return False


def check_model_available(model: str) -> bool:
    try:
        response = httpx.get(
            f"{settings.ollama_base_url}/api/tags",
            timeout=5.0
        )
        if response.status_code == 200:
            models = response.json().get("models", [])
            names = [m["name"].split(":")[0] for m in models]
            return model.split(":")[0] in names
        return False
    except Exception:
        return False


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    conversation_history: list[dict] = None
) -> LLMResponse:

    context = format_context(chunks)
    prompt = SYSTEM_PROMPT + "\n\n" + RAG_PROMPT_TEMPLATE.format(
        context=context,
        query=query
    )

    logger.debug(f"Calling Ollama ({settings.ollama_model})...")

    try:
        response = httpx.post(
            f"{settings.ollama_base_url}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": settings.llm_temperature,
                    "num_predict": settings.llm_max_tokens,
                    "top_p": 0.9,
                }
            },
            timeout=600.0
        )
        response.raise_for_status()
        data = response.json()
        answer = data.get("response", "No response generated.")
        tokens = data.get("eval_count", 0) + data.get("prompt_eval_count", 0)

    except httpx.TimeoutException:
        raise RuntimeError("Ollama timed out. Try a shorter question.")
    except httpx.ConnectError:
        raise RuntimeError("Cannot connect to Ollama.")
    except Exception as e:
        raise RuntimeError(f"Ollama error: {str(e)}")

    sources = list({f"{c.source} (p.{c.page_num})" for c in chunks})
    logger.success(f"Generated answer: {len(answer)} chars")

    return LLMResponse(
        answer=answer,
        model=f"ollama/{settings.ollama_model}",
        chunks_used=len(chunks),
        sources=sources,
        tokens_used=tokens
    )