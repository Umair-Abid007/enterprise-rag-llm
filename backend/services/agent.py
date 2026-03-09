"""
Agent Orchestration Layer
Rule-based tool selection for speed + final answer generation
"""
import time
import httpx
from loguru import logger
from dataclasses import dataclass
from services.tools import execute_tool, get_available_tools
from core.config import get_settings

settings = get_settings()


@dataclass
class AgentResponse:
    answer: str
    tools_used: list[str]
    tool_outputs: dict
    agent_reasoning: str
    retrieval_score: float
    response_time: float
    tokens_used: int
    model: str
    sources: list[str]


def decide_tools(query: str) -> list[str]:
    """
    Rule-based tool selection — no LLM call needed.
    Much faster than asking Ollama to decide.
    """
    query_lower = query.lower()
    tools = ["document_retrieval"]  # always include

    if any(word in query_lower for word in [
        "summarize", "summary", "overview",
        "brief", "outline", "describe"
    ]):
        tools.append("summarization")

    if any(word in query_lower for word in [
        "extract", "list", "dates", "names",
        "numbers", "when", "who", "how many", "how much"
    ]):
        tools.append("structured_extraction")

    if any(word in query_lower for word in [
        "report", "analysis", "formal", "generate report"
    ]):
        tools.append("report_generation")

    logger.info(f"Agent selected tools: {tools}")
    return tools


def generate_final_answer(
    query: str,
    tool_outputs: dict,
    agent_reasoning: str
) -> tuple[str, int]:
    """
    Generate final answer by combining all tool outputs.
    Returns (answer, tokens_used)
    """
    context_parts = []
    for tool_name, output in tool_outputs.items():
        if output.get("success") and output.get("result"):
            context_parts.append(
                f"[{tool_name} Output]\n{output['result']}"
            )

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are an enterprise AI assistant.

You have researched the user query using these tools:

{context}

---

User Query: {query}

Provide a clear, professional answer based on the tool outputs above.
Cite sources as [Source: filename, Page X].
Use bullet points for lists.
Be concise and precise.

ANSWER:"""

    try:
        response = httpx.post(
            f"{settings.ollama_base_url}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 512,
                }
            },
            timeout=600.0
        )
        response.raise_for_status()
        data = response.json()
        answer = data.get("response", "Could not generate answer.")
        tokens = data.get("eval_count", 0) + data.get("prompt_eval_count", 0)
        return answer, tokens
    except httpx.TimeoutException:
        return "Request timed out. Please try a shorter question.", 0
    except Exception as e:
        logger.error(f"Final answer generation failed: {e}")
        return f"Error: {str(e)}", 0


def run_agent(
    query: str,
    doc_ids: list[str] = None,
    conversation_history: list[dict] = None
) -> AgentResponse:
    """
    Main agent function.
    1. Decides which tools to use (rule-based, fast)
    2. Executes each tool
    3. Generates final answer
    4. Returns complete response
    """
    start_time = time.time()
    logger.info(f"Agent starting for: {query[:80]}")

    # ── Step 1: Decide tools ──────────────────────────────────
    selected_tools = decide_tools(query)
    agent_reasoning = f"Query analyzed. Selected tools: {', '.join(selected_tools)}. "

    # ── Step 2: Execute each tool ─────────────────────────────
    tool_outputs = {}
    all_sources = []
    total_score = 0
    score_count = 0

    for tool_key in selected_tools:
        logger.info(f"Executing tool: {tool_key}")
        output = execute_tool(tool_key, query, doc_ids)
        tool_outputs[tool_key] = output

        if output.get("sources"):
            all_sources.extend(output["sources"])

        if tool_key == "document_retrieval" and output.get("chunks"):
            for chunk in output["chunks"]:
                total_score += chunk.get("score", 0)
                score_count += 1

        agent_reasoning += (
            f"{tool_key}: "
            f"{'success' if output.get('success') else 'failed'}. "
        )

    # ── Step 3: Calculate retrieval score ─────────────────────
    avg_score = total_score / score_count if score_count > 0 else 0.0

    # ── Step 4: Generate final answer ────────────────────────
    agent_reasoning += "Synthesizing tool outputs into final answer."
    answer, tokens = generate_final_answer(query, tool_outputs, agent_reasoning)

    # ── Step 5: Calculate response time ──────────────────────
    response_time = time.time() - start_time
    unique_sources = list(set(all_sources))

    logger.success(
        f"Agent completed in {response_time:.1f}s | "
        f"Tools: {selected_tools} | "
        f"Score: {avg_score:.3f}"
    )

    return AgentResponse(
        answer=answer,
        tools_used=selected_tools,
        tool_outputs=tool_outputs,
        agent_reasoning=agent_reasoning,
        retrieval_score=avg_score,
        response_time=response_time,
        tokens_used=tokens,
        model=f"ollama/{settings.ollama_model}",
        sources=unique_sources
    )