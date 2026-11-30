"""Data ingestion layer Pydantic and LangGraph state contracts."""

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field


class TextChunk(BaseModel):
    """Represents one indexed text segment with attribution metadata."""

    chunk_id: str
    text: str
    chunk_index: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedTable(BaseModel):
    """Structured tabular dataset parsed from a CSV file or Excel worksheet."""

    table_name: str
    sheet_name: str
    source: str
    columns: list[str]
    column_types: dict[str, str]
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0


class IngestedFileResult(BaseModel):
    """Outcome summary produced by an ingestion graph branch for a single file."""

    document_id: str
    filename: str
    file_path: str
    namespace: str
    parser_flow: Literal["text", "tabular"]
    chunks_upserted: int = 0
    tables_loaded: list[str] = Field(default_factory=list)
    rows_loaded: int = 0


class IngestionItemInput(TypedDict):
    """Descriptor for one locally stored file entering the ingestion graph."""

    document_id: str
    filename: str
    file_path: str
    parser_flow: str


class BatchIngestionState(TypedDict):
    """Shared state across parallel file-ingestion branches."""

    namespace: str
    items: list[IngestionItemInput]
    chunk_size: int
    chunk_overlap: int
    results: Annotated[list[IngestedFileResult], operator.add]


class FileIngestionState(TypedDict):
    """Isolated branch payload dispatched per file via LangGraph Send."""

    namespace: str
    document_id: str
    filename: str
    file_path: str
    parser_flow: str
    chunk_size: int
    chunk_overlap: int
