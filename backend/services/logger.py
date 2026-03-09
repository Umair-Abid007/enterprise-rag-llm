"""
Query Logger — Saves every query, answer, tools used to SQLite
Also tracks MLflow style metrics
"""
import json
import time
import mlflow
from datetime import datetime
from database.models import QueryLog, DocumentLog, init_db, SessionLocal
from loguru import logger

# Initialize database on import
init_db()

# Setup MLflow
try:
    mlflow.set_experiment("Enterprise_RAG_System")
except Exception as e:
    logger.warning(f"MLflow setup failed (non-critical): {e}")


def log_query(
    query_text: str,
    answer_text: str,
    documents_used: list[str],
    tools_used: list[str],
    tool_outputs: dict,
    agent_reasoning: str,
    retrieval_score: float,
    response_time: float,
    tokens_used: int,
    model_used: str
) -> int:
    """Save a complete query session to SQLite database."""
    db = SessionLocal()
    try:
        record = QueryLog(
            query_text=query_text,
            answer_text=answer_text,
            documents_used=", ".join(documents_used) if documents_used else "",
            tools_used=", ".join(tools_used) if tools_used else "",
            tool_outputs=json.dumps(tool_outputs),
            agent_reasoning=agent_reasoning,
            retrieval_score=float(retrieval_score or 0),
            response_time=float(response_time or 0),
            tokens_used=int(tokens_used or 0),
            model_used=model_used,
            timestamp=datetime.utcnow()
        )
        db.add(record)
        db.commit()
        db.refresh(record)

        # Log to MLflow
        try:
            with mlflow.start_run(run_name=f"query_{record.id}"):
                mlflow.log_param("query", query_text[:100])
                mlflow.log_param("model", model_used)
                mlflow.log_param("tools_used", ", ".join(tools_used))
                mlflow.log_metric("retrieval_score", float(retrieval_score or 0))
                mlflow.log_metric("response_time", float(response_time or 0))
                mlflow.log_metric("tokens_used", float(tokens_used or 0))
                mlflow.log_metric("num_tools_used", float(len(tools_used)))
        except Exception as e:
            logger.warning(f"MLflow logging failed (non-critical): {e}")

        logger.success(f"Query logged with id={record.id}")
        return record.id

    except Exception as e:
        logger.error(f"Failed to log query: {e}")
        db.rollback()
        return -1
    finally:
        db.close()


def log_document(
    doc_id: str,
    filename: str,
    total_pages: int,
    total_chunks: int,
    extraction_quality: str,
    file_size: int
):
    """Save document upload record to database."""
    db = SessionLocal()
    try:
        record = DocumentLog(
            doc_id=doc_id,
            filename=filename,
            total_pages=total_pages,
            total_chunks=total_chunks,
            extraction_quality=extraction_quality,
            file_size=file_size,
            uploaded_at=datetime.utcnow()
        )
        db.add(record)
        db.commit()
        logger.success(f"Document logged: {filename}")
    except Exception as e:
        logger.error(f"Failed to log document: {e}")
        db.rollback()
    finally:
        db.close()


def get_all_history() -> list[dict]:
    """Get all query history from database."""
    db = SessionLocal()
    try:
        records = db.query(QueryLog).order_by(
            QueryLog.timestamp.desc()
        ).all()
        return [
            {
                "id": r.id,
                "query": r.query_text,
                "answer": r.answer_text,
                "documents_used": r.documents_used,
                "tools_used": r.tools_used,
                "agent_reasoning": r.agent_reasoning,
                "retrieval_score": r.retrieval_score or 0,
                "response_time": r.response_time or 0,
                "tokens_used": r.tokens_used or 0,
                "model_used": r.model_used,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None
            }
            for r in records
        ]
    except Exception as e:
        logger.error(f"Failed to get history: {e}")
        return []
    finally:
        db.close()


def get_system_metrics() -> dict:
    """Get overall system performance metrics."""
    db = SessionLocal()
    try:
        records = db.query(QueryLog).all()
        doc_records = db.query(DocumentLog).all()

        total = len(records)
        doc_count = len(doc_records)

        if not records:
            return {
                "total_queries": 0,
                "avg_response_time": 0.0,
                "avg_retrieval_score": 0.0,
                "avg_tokens_used": 0,
                "total_documents": doc_count,
                "most_used_tools": []
            }

        avg_response = sum(
            r.response_time for r in records if r.response_time
        ) / total

        avg_score = sum(
            r.retrieval_score for r in records if r.retrieval_score
        ) / total

        avg_tokens = sum(
            r.tokens_used for r in records if r.tokens_used
        ) / total

        tool_counts = {}
        for r in records:
            if r.tools_used:
                for tool in r.tools_used.split(", "):
                    tool = tool.strip()
                    if tool:
                        tool_counts[tool] = tool_counts.get(tool, 0) + 1

        most_used = sorted(
            tool_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return {
            "total_queries": total,
            "avg_response_time": round(avg_response, 2),
            "avg_retrieval_score": round(avg_score, 4),
            "avg_tokens_used": round(avg_tokens),
            "total_documents": doc_count,
            "most_used_tools": [
                {"tool": t, "count": c} for t, c in most_used[:5]
            ]
        }
    except Exception as e:
        logger.error(f"Failed to get metrics: {e}")
        return {
            "total_queries": 0,
            "avg_response_time": 0.0,
            "avg_retrieval_score": 0.0,
            "avg_tokens_used": 0,
            "total_documents": 0,
            "most_used_tools": []
        }
    finally:
        db.close()


def delete_history_entry(entry_id: int) -> bool:
    """Delete a specific history entry."""
    db = SessionLocal()
    try:
        record = db.query(QueryLog).filter(
            QueryLog.id == entry_id
        ).first()
        if record:
            db.delete(record)
            db.commit()
            return True
        return False
    except Exception as e:
        logger.error(f"Failed to delete history entry: {e}")
        db.rollback()
        return False
    finally:
        db.close()