"""
Vector Store — ChromaDB operations.
"""
from loguru import logger
from core.database import get_or_create_collection
from services.embedder import embed_texts
from services.chunker import Chunk


def add_chunks(doc_id: str, chunks: list[Chunk]) -> int:
    if not chunks:
        return 0

    collection = get_or_create_collection()
    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)
    ids = [c.id for c in chunks]
    metadatas = [{
        "doc_id": c.doc_id,
        "source": c.source,
        "page_num": c.page_num,
        "chunk_index": c.chunk_index,
        "total_chunks": c.total_chunks,
        "is_table": str(c.is_table),
        "word_count": c.word_count,
    } for c in chunks]

    batch_size = 500
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            documents=texts[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size]
        )

    logger.success(f"Stored {len(chunks)} chunks for doc_id={doc_id}")
    return len(chunks)


def query_similar(query_embedding: list[float], top_k: int = 6, doc_ids: list[str] = None) -> dict:
    collection = get_or_create_collection()
    where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count() or 1),
        where=where,
        include=["documents", "metadatas", "distances"]
    )


def delete_document(doc_id: str) -> int:
    collection = get_or_create_collection()
    results = collection.get(where={"doc_id": doc_id})
    ids = results.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    logger.info(f"Deleted {len(ids)} chunks for doc_id={doc_id}")
    return len(ids)


def list_documents() -> list[dict]:
    collection = get_or_create_collection()
    results = collection.get(include=["metadatas"])
    docs = {}
    for meta in results.get("metadatas", []):
        doc_id = meta.get("doc_id")
        if doc_id and doc_id not in docs:
            docs[doc_id] = {
                "doc_id": doc_id,
                "source": meta.get("source", ""),
                "total_chunks": meta.get("total_chunks", 0)
            }
    return list(docs.values())


def get_collection_stats() -> dict:
    collection = get_or_create_collection()
    return {"total_chunks": collection.count(), "total_documents": len(list_documents())}