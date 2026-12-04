"""情景记忆：发生过什么（时间、参与者、摘要、显著度）。"""
from __future__ import annotations

from typing import Any, List, Optional

from .stores.base import BaseMemoryStore
from .types import MemoryItem


class EpisodicMemory:
    def __init__(self, store: BaseMemoryStore) -> None:
        self.store = store

    def record(
        self,
        text: str,
        *,
        scope: str = "default",
        actor: str = "",
        salience: float = 0.5,
        data: Optional[dict] = None,
        ts: Optional[str] = None,
    ) -> MemoryItem:
        item = MemoryItem(
            kind="episodic",
            text=text,
            scope=scope,
            data={"actor": actor, "salience": salience, **(data or {})},
            confidence=float(salience),
            source=actor or "runtime",
        )
        if ts:
            item.created_at = ts
        self.store.write(item)
        return item

    def timeline(self, scope: Optional[str] = None, limit: int = 20) -> List[MemoryItem]:
        return self.store.all(kind="episodic", scope=scope)[:limit]

    def search(self, text: str, *, scope: Optional[str] = None, limit: int = 10) -> List[MemoryItem]:
        return self.store.search(text, kind="episodic", scope=scope, limit=limit)

    def count(self, scope: Optional[str] = None) -> int:
        return self.store.count("episodic", scope)
