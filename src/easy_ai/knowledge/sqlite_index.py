"""SQLite FTS5 索引：标准库、持久化、适合单机中等语料。"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import List, Sequence

from .text import fts_document, fts_query
from .types import Chunk, Hit

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    text TEXT NOT NULL,
    raw_text TEXT NOT NULL DEFAULT '',
    idx INTEGER NOT NULL DEFAULT 0,
    start INTEGER NOT NULL DEFAULT 0,
    end INTEGER NOT NULL DEFAULT 0,
    metadata TEXT NOT NULL DEFAULT '{}',
    tokens TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    tokens,
    tokenize = 'unicode61'
);
"""


class SqliteFTSIndex:
    name = "sqlite-fts"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})
        self.path = Path(str(self.config.get("path", ".peasy/index.sqlite3"))).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def add(self, chunks: Sequence[Chunk]) -> int:
        with self._lock:
            for chunk in chunks:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks
                    (chunk_id, doc_id, text, raw_text, idx, start, end, metadata, tokens)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id, chunk.doc_id, chunk.text, chunk.raw_text,
                        chunk.index, chunk.start, chunk.end,
                        json.dumps(chunk.metadata, ensure_ascii=False),
                        fts_document(chunk.text),
                    ),
                )
                self._conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk.chunk_id,))
                self._conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, tokens) VALUES (?, ?)",
                    (chunk.chunk_id, fts_document(chunk.text)),
                )
            self._conn.commit()
        return len(chunks)

    def remove(self, chunk_ids: Sequence[str]) -> int:
        if not chunk_ids:
            return 0
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM chunks WHERE chunk_id IN ({placeholders})", list(chunk_ids)
            )
            self._conn.execute(
                f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})", list(chunk_ids)
            )
            self._conn.commit()
            return cursor.rowcount

    def remove_doc(self, doc_id: str) -> int:
        with self._lock:
            ids = [row["chunk_id"] for row in self._conn.execute(
                "SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)
            )]
        return self.remove(ids)

    def search(self, query: str, *, top_k: int = 8) -> List[Hit]:
        match = fts_query(query)
        if not match:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.text, c.raw_text, c.metadata, c.idx,
                       bm25(chunks_fts) AS rank
                FROM chunks_fts
                JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (match, top_k),
            ).fetchall()
        results = []
        for row in rows:
            try:
                metadata = json.loads(row["metadata"])
            except json.JSONDecodeError:
                metadata = {}
            results.append(
                Hit(
                    text=row["text"],
                    score=float(-row["rank"]),
                    doc_id=row["doc_id"],
                    chunk_id=row["chunk_id"],
                    metadata={**metadata, "raw_text": row["raw_text"], "index": row["idx"]},
                )
            )
        return results

    def clear(self) -> int:
        with self._lock:
            count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM chunks_fts")
            self._conn.commit()
            return int(count)

    def stats(self) -> dict:
        with self._lock:
            count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            docs = self._conn.execute("SELECT COUNT(DISTINCT doc_id) FROM chunks").fetchone()[0]
        return {"backend": self.name, "count": int(count), "docs": int(docs)}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
