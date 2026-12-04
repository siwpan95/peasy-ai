"""索引管理：增量构建、持久化、检索、删除。"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..kernel.config import Config
from ..kernel.errors import ConfigError
from .bm25 import BM25Index
from .chunk import chunk_document
from .hybrid import HybridRetriever
from .manifest import IndexManifest
from .rerank import LexicalReranker
from .source import load_documents
from .sqlite_index import SqliteFTSIndex
from .types import Hit

_log = logging.getLogger(__name__)


def create_index(backend: str, path: str):
    if backend == "memory":
        return BM25Index()
    if backend == "sqlite":
        try:
            return SqliteFTSIndex({"path": path})
        except Exception as exc:  # pragma: no cover - FTS5 缺失
            _log.warning("SQLite FTS5 不可用，回退 BM25：%s", exc)
            return BM25Index()
    raise ConfigError(f"未知索引后端：{backend}；可用：memory / sqlite")


class IndexManager:
    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or Config.load()
        index_cfg = self.config.get("knowledge.index", {}) or {}
        self.backend = str(index_cfg.get("backend", "sqlite"))
        self.path = str(index_cfg.get("path", ".peasy/index.sqlite3"))
        self.index = create_index(self.backend, self.path)
        self.manifest_path = Path(self.path + ".manifest.json")
        self.manifest = IndexManifest.load(self.manifest_path)
        chunk_cfg = self.config.get("knowledge.chunk", {}) or {}
        self.strategy = str(chunk_cfg.get("strategy", "heading"))
        self.size = int(chunk_cfg.get("size", 800) or 800)
        self.overlap = int(chunk_cfg.get("overlap", 80) or 80)
        retrieval = self.config.get("knowledge.retrieval", {}) or {}
        self.mode = str(retrieval.get("mode", "bm25"))
        self.top_k = int(retrieval.get("top_k", 8) or 8)
        self.rerank = bool(retrieval.get("rerank", False))
        reranker = LexicalReranker() if self.rerank else None
        self.retriever = HybridRetriever(self.index, vector=None, reranker=reranker)

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def build(
        self,
        sources: Optional[Sequence[str]] = None,
        *,
        force: bool = False,
    ) -> Dict[str, Any]:
        if sources is None:
            configured = self.config.get("knowledge.sources", []) or []
            sources = [configured] if isinstance(configured, str) else list(configured)
        if not sources:
            raise ConfigError("没有配置 knowledge.sources，也没有传 sources")

        documents = load_documents(list(sources))
        if not documents:
            raise ConfigError(f"没有可索引的文本文件：{sources}")

        if self.backend == "memory" and self.index.stats().get("count", 0) == 0:
            force = True
        previous = dict(self.manifest.docs)
        current = {doc.doc_id: doc.content_hash for doc in documents}
        removed = 0
        for doc_id in previous:
            if doc_id not in current:
                removed += self.index.remove_doc(doc_id)

        added_docs = skipped = added_chunks = 0
        for document in documents:
            if not force and previous.get(document.doc_id) == document.content_hash:
                skipped += 1
                continue
            if document.doc_id in previous:
                self.index.remove_doc(document.doc_id)
            chunks = chunk_document(
                document, strategy=self.strategy, size=self.size, overlap=self.overlap
            )
            added_chunks += self.index.add(chunks)
            added_docs += 1

        stats = self.index.stats()
        self.manifest = IndexManifest(
            created_at=_now(),
            backend=stats.get("backend", self.backend),
            chunk_count=int(stats.get("count", 0)),
            doc_count=len(current),
            docs=current,
            source_hash=_source_hash(current),
        )
        self.manifest.save(self.manifest_path)
        return {
            "documents": len(documents),
            "added_docs": added_docs,
            "skipped_docs": skipped,
            "removed_docs": removed,
            "added_chunks": added_chunks,
            "chunks": self.manifest.chunk_count,
            "backend": self.manifest.backend,
        }

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(self, query: str, *, top_k: Optional[int] = None, mode: Optional[str] = None) -> List[Hit]:
        return self.retriever.search(
            query,
            top_k=top_k or self.top_k,
            mode=mode or self.mode,
        )

    # ------------------------------------------------------------------
    # 运维
    # ------------------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        data = self.index.stats()
        data.update(
            {
                "mode": self.mode,
                "manifest": self.manifest.to_dict(),
                "path": self.path,
            }
        )
        return data

    def drop(self) -> int:
        count = self.index.clear()
        try:
            self.manifest_path.unlink(missing_ok=True)
        except OSError:
            pass
        self.manifest = IndexManifest()
        return count

    def close(self) -> None:
        close = getattr(self.index, "close", None)
        if callable(close):
            close()


def _source_hash(docs: Dict[str, str]) -> str:
    payload = "\n".join(f"{key}:{docs[key]}" for key in sorted(docs))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
