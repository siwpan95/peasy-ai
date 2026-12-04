"""知识层：摄取、切块、索引、混合检索、重排、引用。"""
from __future__ import annotations

from typing import Any, Sequence

from .bm25 import BM25Index
from .chunk import chunk_document
from .citation import citation_coverage, format_citations, render_context
from .hybrid import HybridRetriever, rrf
from .index import IndexManager, create_index
from .manifest import IndexManifest
from .query import KnowledgeBase
from .rerank import LexicalReranker, ProviderReranker
from .source import content_hash, load_documents
from .sqlite_index import SqliteFTSIndex
from .text import fts_document, fts_query, tokens
from .types import Chunk, Document, Hit
from .vector import HashingEmbedder, MemoryVectorIndex


class NullIndex:
    name = "null"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def add(self, items: Sequence[Any]) -> int:
        return 0

    def search(self, query: str, *, top_k: int = 8) -> list[Hit]:
        return []

    def delete(self, ids: Sequence[str]) -> int:
        return 0

    def stats(self) -> dict:
        return {"backend": "null", "count": 0}


class NullRetriever:
    name = "null"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def retrieve(self, query: str, *, top_k: int = 8) -> list[Hit]:
        return []


__all__ = [
    "BM25Index",
    "Chunk",
    "Document",
    "HashingEmbedder",
    "Hit",
    "HybridRetriever",
    "IndexManager",
    "IndexManifest",
    "KnowledgeBase",
    "LexicalReranker",
    "MemoryVectorIndex",
    "NullIndex",
    "NullRetriever",
    "ProviderReranker",
    "SqliteFTSIndex",
    "chunk_document",
    "citation_coverage",
    "content_hash",
    "create_index",
    "format_citations",
    "fts_document",
    "fts_query",
    "load_documents",
    "render_context",
    "rrf",
    "tokens",
]
