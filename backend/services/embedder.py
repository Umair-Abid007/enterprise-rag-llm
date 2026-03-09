"""
Embedder — HuggingFace Sentence Transformers (FREE, runs locally)
Model: all-MiniLM-L6-v2 — 384 dims, 80MB, very fast
"""
from sentence_transformers import SentenceTransformer
from loguru import logger
from core.config import get_settings

settings = get_settings()
_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        _model = SentenceTransformer(settings.embedding_model)
        logger.success(f"Model loaded. Dim: {_model.get_sentence_embedding_dimension()}")
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=len(texts) > 50,
        normalize_embeddings=True,
        convert_to_numpy=True
    )
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    model = get_model()
    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )
    return embedding[0].tolist()


def get_embedding_dim() -> int:
    return get_model().get_sentence_embedding_dimension()