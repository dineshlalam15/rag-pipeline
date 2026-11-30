"""Text chunking via LangChain recursive splitters with deterministic chunk IDs."""

import hashlib
from pathlib import Path
from typing import Any

from langchain_text_splitters import MarkdownTextSplitter, RecursiveCharacterTextSplitter

from app.settings import get_settings
from app.contracts.ingestion import TextChunk

_TEXT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _helper_make_chunk_id(document_id: str, chunk_index: int) -> str:
    raw = f"{document_id}:{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _helper_splitter(
    source: str,
    chunk_size: int,
    chunk_overlap: int,
) -> RecursiveCharacterTextSplitter:
    """Return a Markdown-aware or recursive plain-text splitter for the file extension."""
    ext = Path(source).suffix.lower().lstrip(".")
    if ext == "md":
        return MarkdownTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_TEXT_SEPARATORS,
    )


def resolve_chunk_config(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[int, int]:
    """Resolve chunk size and overlap from explicit arguments or .env settings."""
    settings = get_settings()
    resolved_size = chunk_size if chunk_size is not None else settings.chunk_size
    resolved_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    if resolved_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if resolved_overlap < 0 or resolved_overlap >= resolved_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")
    return resolved_size, resolved_overlap


def split_text_into_chunks(
    text: str,
    document_id: str,
    source: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """Split text into overlapping chunks using RecursiveCharacterTextSplitter."""
    resolved_chunk_size, resolved_chunk_overlap = resolve_chunk_config(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    stripped = text.strip()
    if not stripped:
        return []

    splitter = _helper_splitter(
        source=source,
        chunk_size=resolved_chunk_size,
        chunk_overlap=resolved_chunk_overlap,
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
