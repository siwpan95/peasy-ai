"""JSON 文件记忆存储：零依赖、原子写、适合单机小数据量。"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from ..types import MemoryItem
from .base import BaseMemoryStore


class JsonMemoryStore(BaseMemoryStore):
    name = "json"

    def __init__(self, config: dict | None = None) -> None:
        super().__init__(config)
        self.path = Path(str(self.config.get("path", ".peasy/memory.json"))).expanduser()
        self._items: Dict[str, MemoryItem] = {}
        self._lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        rows = payload.get("items", []) if isinstance(payload, dict) else []
        for row in rows:
            try:
                item = MemoryItem.from_dict(row)
            except TypeError:
                continue
            self._items[item.id] = item

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "items": [item.to_dict() for item in self._items.values()]}
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temp, self.path)

    def write(self, item: MemoryItem) -> str:
        with self._lock:
            self._items[item.id] = item
            self._flush()
        return item.id

    def get(self, item_id: str) -> Optional[MemoryItem]:
        with self._lock:
            return self._items.get(item_id)

    def all(self, kind: Optional[str] = None, scope: Optional[str] = None) -> List[MemoryItem]:
        with self._lock:
            items = list(self._items.values())
        if kind:
            items = [item for item in items if item.kind == kind]
        if scope:
            items = [item for item in items if item.scope == scope]
        return sorted(items, key=lambda item: item.created_at, reverse=True)

    def forget(self, selector: Union[dict, str, Iterable[str]]) -> int:
        ids, kind, scope, before, text = _normalize_selector(selector)
        removed = 0
        with self._lock:
            for item_id, item in list(self._items.items()):
                if ids and item_id not in ids:
                    continue
                if kind and item.kind != kind:
                    continue
                if scope and item.scope != scope:
                    continue
                if before and item.created_at >= before:
                    continue
                if text and not self._matches(item, text.lower()):
                    continue
                self._items.pop(item_id, None)
                removed += 1
            if removed:
                self._flush()
        return removed

    def clear(self) -> int:
        with self._lock:
            count = len(self._items)
            self._items.clear()
            self._flush()
        return count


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
