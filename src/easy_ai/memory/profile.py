"""画像记忆：偏好、约束、同意范围。"""
from __future__ import annotations

import json
from typing import Any, Dict

from .stores.base import BaseMemoryStore
from .types import MemoryItem, utc_now


class ProfileMemory:
    def __init__(self, store: BaseMemoryStore) -> None:
        self.store = store

    def set(self, key: str, value: Any, *, scope: str = "default", source: str = "user") -> MemoryItem:
        current = self.store.search(
            {"subject": scope, "predicate": key, "scope": scope, "at": utc_now()},
            kind="profile",
            limit=1,
        )
        if current:
            item = current[0]
            item.object = json.dumps(value, ensure_ascii=False)
            item.text = f"{key}={item.object}"
            item.data["value"] = value
            item.source = source
            self.store.write(item)
            return item
        item = MemoryItem(
            kind="profile",
            text=f"{key}={json.dumps(value, ensure_ascii=False)}",
            scope=scope,
            subject=scope,
            predicate=key,
            object=json.dumps(value, ensure_ascii=False),
            data={"value": value},
            source=source,
        )
        self.store.write(item)
        return item

    def get(self, key: str, *, scope: str = "default", default: Any = None) -> Any:
        items = self.store.search(
            {"subject": scope, "predicate": key, "scope": scope, "at": utc_now()},
            kind="profile",
            limit=1,
        )
        if not items:
            return default
        return items[0].data.get("value", default)

    def all(self, scope: str = "default") -> Dict[str, Any]:
        items = self.store.search("", kind="profile", scope=scope, limit=1000)
        return {item.predicate or "": item.data.get("value") for item in items}
