"""Text chunking via LangChain recursive splitters with deterministic chunk IDs."""

import hashlib
from pathlib import Path
from typing import Any

from langchain_text_splitters import MarkdownTextSplitter, RecursiveCharacterTextSplitter

from app.contracts.ingestion import TextChunk

_TEXT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _helper_make_chunk_id(document_id: str, chunk_index: int) -> str:
    raw = f"{document_id}:{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _helper_build_splitter(
    source: str,
    chunk_size: int,
    chunk_overlap: int,
) -> RecursiveCharacterTextSplitter:
    ext = Path(source).suffix.lower().lstrip(".")
    if ext == "md":
        return MarkdownTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_TEXT_SEPARATORS,
    )


def split_text_into_chunks(
    text: str,
    document_id: str,
    source: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    extra_metadata: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """Split text into overlapping chunks using RecursiveCharacterTextSplitter."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    stripped = text.strip()
    if not stripped:
        return []

    splitter = _helper_build_splitter(
        source=source,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    raw_segments = splitter.split_text(stripped)

    chunks: list[TextChunk] = []
    base_meta = dict(extra_metadata or {})
    index = 0

    for raw_segment in raw_segments:
        segment = raw_segment.strip()
        if not segment:
            continue
        meta = {
            **base_meta,
            "document_id": document_id,
            "source": source,
            "chunk_index": index,
            "text": segment,
        }
        chunks.append(
            TextChunk(
                chunk_id=_helper_make_chunk_id(document_id, index),
                text=segment,
                chunk_index=index,
                metadata=meta,
            )
        )
        index += 1

    return chunks
