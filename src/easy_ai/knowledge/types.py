"""知识层公共类型：文档、切块、命中。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class Document:
    doc_id: str
    source: str
    text: str
    title: str = ""
    content_hash: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    raw_text: str = ""
    index: int = 0
    start: int = 0
    end: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "raw_text": self.raw_text,
            "index": self.index,
            "start": self.start,
            "end": self.end,
            "metadata": dict(self.metadata),
        }


@dataclass
class Hit:
    text: str
    score: float = 0.0
    doc_id: str = ""
    chunk_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def citation(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 6),
            **self.metadata,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "score": round(self.score, 6),
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "metadata": dict(self.metadata),
        }
