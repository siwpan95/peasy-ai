"""语义记忆：事实、有效期、冲突消解、置信度。"""
from __future__ import annotations

from typing import Any, List, Optional

from .stores.base import BaseMemoryStore
from .types import MemoryItem, utc_now


class SemanticMemory:
    """同一 (scope, subject, predicate) 下只保留一条当前事实，旧事实保留历史。"""

    def __init__(self, store: BaseMemoryStore, decay_days: int = 90) -> None:
        self.store = store
        self.decay_days = int(decay_days)

    def assert_fact(
        self,
        subject: str,
        predicate: str,
        object_value: str,
        *,
        scope: str = "default",
        confidence: float = 1.0,
        source: str = "",
        valid_from: Optional[str] = None,
        data: Optional[dict] = None,
    ) -> MemoryItem:
        at = valid_from or utc_now()
        current = self.store.search(
            {"subject": subject, "predicate": predicate, "scope": scope, "at": at},
            kind="semantic",
            limit=100,
        )
        for old in current:
            if old.valid_to is not None:
                continue
            if old.object == object_value:
                old.confidence = min(1.0, old.confidence + 0.05)
                old.source = source or old.source
                self.store.write(old)
                return old
            old.valid_to = at
            self.store.write(old)
        item = MemoryItem(
            kind="semantic",
            text=f"{subject} {predicate} {object_value}",
            scope=scope,
            subject=subject,
            predicate=predicate,
            object=object_value,
            valid_from=at,
            confidence=float(confidence),
            source=source,
            data=dict(data or {}),
        )
        self.store.write(item)
        return item

    def query(
        self,
        *,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        scope: Optional[str] = None,
        at: Optional[str] = None,
        limit: int = 20,
    ) -> List[MemoryItem]:
        return self.store.search(
            {"subject": subject, "predicate": predicate, "scope": scope, "at": at},
            kind="semantic",
            limit=limit,
        )

    def invalidate(self, item_id: str, at: Optional[str] = None) -> bool:
        item = self.store.get(item_id)
        if item is None or item.kind != "semantic":
            return False
        item.valid_to = at or utc_now()
        self.store.write(item)
        return True

    def facts(self, scope: Optional[str] = None) -> List[MemoryItem]:
        return self.query(scope=scope, at=utc_now(), limit=1000)
