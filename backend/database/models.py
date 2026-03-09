"""
SQLite Database Models
Tracks all queries, answers, tools used and MLflow metrics
"""
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

Base = declarative_base()


class QueryLog(Base):
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    query_text = Column(Text, nullable=False)
    answer_text = Column(Text, nullable=False)
    documents_used = Column(Text)
    tools_used = Column(Text)
    tool_outputs = Column(Text)
    agent_reasoning = Column(Text)
    retrieval_score = Column(Float)
    response_time = Column(Float)
    tokens_used = Column(Integer)
    model_used = Column(String(100))
    timestamp = Column(DateTime, default=datetime.utcnow)


class DocumentLog(Base):
    __tablename__ = "document_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(100), nullable=False)
    filename = Column(String(255), nullable=False)
    total_pages = Column(Integer)
    total_chunks = Column(Integer)
    extraction_quality = Column(String(50))
    file_size = Column(Integer)
    uploaded_at = Column(DateTime, default=datetime.utcnow)


class MLflowMetric(Base):
    __tablename__ = "mlflow_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    metric_name = Column(String(100))
    metric_value = Column(Float)
    query_id = Column(Integer)
    timestamp = Column(DateTime, default=datetime.utcnow)


# ── Database setup ──────────────────────────────────────────────
DB_PATH = "sqlite:///./rag_system.db"

engine = create_engine(DB_PATH, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine, checkfirst=True)


def get_db():
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()