"""SQLite 记忆存储：标准库实现，适合几万条以上与多进程读。"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable, List, Optional, Union

from ..types import MemoryItem
from .base import BaseMemoryStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_items (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    text TEXT NOT NULL DEFAULT '',
    data TEXT NOT NULL DEFAULT '{}',
    scope TEXT NOT NULL DEFAULT 'default',
    subject TEXT,
    predicate TEXT,
    object TEXT,
    valid_from TEXT,
    valid_to TEXT,
    confidence REAL NOT NULL DEFAULT 1.0,
    source TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    embedding TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_memory_kind ON memory_items(kind);
CREATE INDEX IF NOT EXISTS idx_memory_scope ON memory_items(scope);
CREATE INDEX IF NOT EXISTS idx_memory_created ON memory_items(created_at);
"""


class SqliteMemoryStore(BaseMemoryStore):
    name = "sqlite"

    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config)
        self.path = Path(str(self.config.get("path", ".peasy/memory.sqlite3"))).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def write(self, item: MemoryItem) -> str:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memory_items
                (id, kind, text, data, scope, subject, predicate, object,
                 valid_from, valid_to, confidence, source, created_at, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    kind=excluded.kind, text=excluded.text, data=excluded.data,
                    scope=excluded.scope, subject=excluded.subject, predicate=excluded.predicate,
                    object=excluded.object, valid_from=excluded.valid_from, valid_to=excluded.valid_to,
                    confidence=excluded.confidence, source=excluded.source,
                    created_at=excluded.created_at, embedding=excluded.embedding
                """,
                (
                    item.id, item.kind, item.text,
                    json.dumps(item.data, ensure_ascii=False), item.scope,
                    item.subject, item.predicate, item.object,
                    item.valid_from, item.valid_to, item.confidence, item.source,
                    item.created_at, json.dumps(item.embedding),
                ),
            )
            self._conn.commit()
        return item.id

    def get(self, item_id: str) -> Optional[MemoryItem]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memory_items WHERE id = ?", (item_id,)
            ).fetchone()
        return _row_to_item(row) if row else None

    def all(self, kind: Optional[str] = None, scope: Optional[str] = None) -> List[MemoryItem]:
        clauses, params = [], []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if scope:
            clauses.append("scope = ?")
            params.append(scope)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memory_items{where} ORDER BY created_at DESC", params
            ).fetchall()
        return [_row_to_item(row) for row in rows]

    def forget(self, selector: Union[dict, str, Iterable[str]]) -> int:
        ids, kind, scope, before, text = _normalize_selector(selector)
        clauses, params = [], []
        if ids:
            clauses.append(f"id IN ({','.join('?' for _ in ids)})")
            params.extend(sorted(ids))
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if scope:
            clauses.append("scope = ?")
            params.append(scope)
        if before:
            clauses.append("created_at < ?")
            params.append(before)
        if text:
            clauses.append("(text LIKE ? OR subject LIKE ? OR predicate LIKE ? OR object LIKE ?)")
            like = f"%{text}%"
            params.extend([like, like, like, like])
        if not clauses:
            return 0
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM memory_items WHERE {' AND '.join(clauses)}", params
            )
            self._conn.commit()
            return cursor.rowcount

    def clear(self) -> int:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM memory_items")
            self._conn.commit()
            return cursor.rowcount

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _row_to_item(row: sqlite3.Row) -> MemoryItem:
    return MemoryItem(
        id=row["id"],
        kind=row["kind"],
        text=row["text"],
        data=_loads(row["data"], {}),
        scope=row["scope"],
        subject=row["subject"],
        predicate=row["predicate"],
        object=row["object"],
        valid_from=row["valid_from"],
        valid_to=row["valid_to"],
        confidence=float(row["confidence"]),
        source=row["source"],
        created_at=row["created_at"],
        embedding=_loads(row["embedding"], []),
    )


def _loads(text: str, default: Any) -> Any:
    try:
        return json.loads(text) if text else default
    except json.JSONDecodeError:
        return default


def _normalize_selector(selector: Union[dict, str, Iterable[str]]):
    if isinstance(selector, str):
        return {selector}, None, None, None, None
    if isinstance(selector, (list, tuple, set)):
        return set(selector), None, None, None, None
    if isinstance(selector, dict):
        ids = set(selector.get("ids") or ([selector["id"]] if selector.get("id") else []))
        return (
            ids,
            selector.get("kind"),
            selector.get("scope"),
            selector.get("before"),
            selector.get("text"),
        )
    return set(), None, None, None, None
