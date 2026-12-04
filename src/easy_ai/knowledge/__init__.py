"""知识层：摄取、切块、索引、混合检索、重排、引用。

P0 只提供 Null 实现；P3 起填充 BM25 / 向量 / 混合检索。
"""
from __future__ import annotations

from typing import Any, Sequence

from .types import Hit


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


__all__ = ["Hit", "NullIndex", "NullRetriever"]
