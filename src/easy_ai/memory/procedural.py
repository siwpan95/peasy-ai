"""程序记忆：技能与可复用的步骤。"""
from __future__ import annotations

from typing import Any, List, Optional

from .stores.base import BaseMemoryStore
from .types import MemoryItem, utc_now


class ProceduralMemory:
    def __init__(self, store: BaseMemoryStore) -> None:
        self.store = store

    def register(
        self,
        name: str,
        description: str = "",
        *,
        path: str = "",
        steps: Optional[List[str]] = None,
        scope: str = "global",
    ) -> MemoryItem:
        current = self.store.search(
            {"subject": name, "predicate": "skill", "scope": scope, "at": utc_now()},
            kind="procedural",
            limit=1,
        )
        if current:
            item = current[0]
            item.text = description or item.text
            item.object = path or item.object
            item.data.update({"steps": list(steps or [])})
            self.store.write(item)
            return item
        item = MemoryItem(
            kind="procedural",
            text=description,
            scope=scope,
            subject=name,
            predicate="skill",
            object=path,
            data={"steps": list(steps or [])},
            source="skill",
        )
        self.store.write(item)
        return item

    def get(self, name: str, scope: str = "global") -> Optional[MemoryItem]:
        items = self.store.search(
            {"subject": name, "predicate": "skill", "scope": scope, "at": utc_now()},
            kind="procedural",
            limit=1,
        )
        return items[0] if items else None

    def list(self, scope: Optional[str] = None) -> List[MemoryItem]:
        return self.store.search("", kind="procedural", scope=scope, limit=1000)
