"""知识库门面：检索 + 上下文 + 引用，供 CLI 与上层 RAG 节点使用。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..kernel.config import Config
from .citation import format_citations, render_context
from .index import IndexManager
from .types import Hit


class KnowledgeBase:
    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or Config.load()
        self.manager = IndexManager(self.config)

    def build(self, sources=None, *, force: bool = False) -> Dict[str, Any]:
        return self.manager.build(sources, force=force)

    def search(self, query: str, *, top_k: int = 8, mode: Optional[str] = None) -> List[Hit]:
        return self.manager.search(query, top_k=top_k, mode=mode)

    def context(self, query: str, *, top_k: int = 8, max_chars: int = 4000) -> Dict[str, Any]:
        hits = self.search(query, top_k=top_k)
        return {
            "query": query,
            "hits": [hit.to_dict() for hit in hits],
            "context": render_context(hits, max_chars=max_chars),
            "citations": format_citations(hits),
        }

    def stats(self) -> Dict[str, Any]:
        return self.manager.stats()

    def drop(self) -> int:
        return self.manager.drop()

    def close(self) -> None:
        self.manager.close()
