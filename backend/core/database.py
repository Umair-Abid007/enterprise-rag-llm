
import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger
from core.config import get_settings

settings = get_settings()
_client = None

def get_chroma_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        logger.info(f"Initializing ChromaDB at {settings.chroma_db_path}")
        _client = chromadb.PersistentClient(
            path=settings.chroma_db_path,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        logger.success("ChromaDB initialized")
    return _client

def get_or_create_collection(name: str = "documents"):
    client = get_chroma_client()
    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"}
    )
    return collection
