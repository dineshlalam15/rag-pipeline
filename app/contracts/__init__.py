"""Centralized Pydantic contracts for API, ingestion, retrieval, and evaluation."""

from app.contracts.api import (
    AskResponse,
    Citation,
    QueryRequest,
    QueryResponse,
    UploadedDocument,
    UploadResponse,
)
from app.contracts.evaluation import EvaluationReport
from app.contracts.ingestion import (
    BatchIngestionState,
    FileIngestionState,
    IngestedFileResult,
    IngestionItemInput,
    ParsedTable,
    TextChunk,
)
from app.contracts.prompts import PromptSpec
from app.contracts.retrieval import QueryResult, RetrievedChunk

__all__ = [
    "AskResponse",
    "BatchIngestionState",
    "Citation",
    "EvaluationReport",
    "FileIngestionState",
    "IngestedFileResult",
    "IngestionItemInput",
    "ParsedTable",
    "PromptSpec",
    "QueryRequest",
    "QueryResponse",
    "QueryResult",
    "RetrievedChunk",
    "TextChunk",
    "UploadedDocument",
    "UploadResponse",
]
