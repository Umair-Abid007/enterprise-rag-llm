"""
Smart Chunker — Recursive character-based splitting.
Preserves paragraph boundaries, handles tables separately.
"""
import re
from dataclasses import dataclass
from loguru import logger
from core.config import get_settings

settings = get_settings()


@dataclass
class Chunk:
    id: str
    text: str
    page_num: int
    source: str
    doc_id: str
    chunk_index: int
    total_chunks: int
    is_table: bool = False
    char_count: int = 0
    word_count: int = 0


def recursive_split(text: str, max_size: int, overlap: int, separators: list[str] = None) -> list[str]:
    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]

    if len(text) <= max_size:
        return [text] if text.strip() else []

    separator = ""
    remaining_seps = separators.copy()

    for sep in separators:
        if sep in text:
            separator = sep
            remaining_seps = separators[separators.index(sep) + 1:]
            break

    splits = text.split(separator)
    chunks = []
    current = ""

    for split in splits:
        candidate = current + (separator if current else "") + split
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(split) > max_size:
                sub_chunks = recursive_split(split, max_size, overlap, remaining_seps)
                chunks.extend(sub_chunks[:-1])
                current = sub_chunks[-1] if sub_chunks else ""
            else:
                current = split

    if current.strip():
        chunks.append(current.strip())

    if overlap > 0 and len(chunks) > 1:
        overlapped = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped.append(chunk)
            else:
                prev = chunks[i - 1]
                prefix = prev[-overlap:].strip()
                space_idx = prefix.find(" ")
                if space_idx > 0:
                    prefix = prefix[space_idx:].strip()
                overlapped.append(f"{prefix} {chunk}" if prefix else chunk)
        return overlapped

    return chunks


def create_chunks(doc_id: str, source: str, pages: list, metadata: dict = None) -> list[Chunk]:
    max_size = settings.max_chunk_size
    overlap = settings.chunk_overlap
    min_size = settings.min_chunk_size

    all_chunks = []

    for page in pages:
        page_num = page.page_num

        for table_text in (page.tables or []):
            if len(table_text.strip()) >= min_size:
                all_chunks.append({
                    "text": f"[Table from page {page_num}]\n{table_text}",
                    "page_num": page_num,
                    "is_table": True
                })

        if not page.text.strip():
            continue

        raw_chunks = recursive_split(page.text, max_size, overlap)
        for raw in raw_chunks:
            cleaned = re.sub(r'\s+', ' ', raw).strip()
            if len(cleaned) >= min_size:
                all_chunks.append({
                    "text": cleaned,
                    "page_num": page_num,
                    "is_table": False
                })

    total = len(all_chunks)
    result = []
    for i, c in enumerate(all_chunks):
        text = c["text"]
        result.append(Chunk(
            id=f"{doc_id}_chunk_{i}",
            text=text,
            page_num=c["page_num"],
            source=source,
            doc_id=doc_id,
            chunk_index=i,
            total_chunks=total,
            is_table=c["is_table"],
            char_count=len(text),
            word_count=len(text.split())
        ))

    logger.info(f"Created {total} chunks for {source}")
    return result

