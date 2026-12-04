"""记忆存储基类：统一 write / search / forget 语义。"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Union

from ..types import MemoryItem


class BaseMemoryStore:
    """所有后端共享的查询与删除语义。"""

    name = "base"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    # ------------------------------------------------------------------
    # 子类实现
    # ------------------------------------------------------------------
    def write(self, item: MemoryItem) -> str:
        raise NotImplementedError

    def get(self, item_id: str) -> Optional[MemoryItem]:
        raise NotImplementedError

    def all(self, kind: Optional[str] = None, scope: Optional[str] = None) -> List[MemoryItem]:
        raise NotImplementedError

    def forget(self, selector: Union[dict, str, Iterable[str]]) -> int:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # 共用查询
    # ------------------------------------------------------------------
    def search(
        self,
        query: Union[str, dict] = "",
        *,
        kind: Optional[str] = None,
        scope: Optional[str] = None,
        limit: int = 10,
        at: Optional[str] = None,
    ) -> List[MemoryItem]:
        if isinstance(query, dict):
            params = dict(query)
        else:
            params = {"text": query}
        kind = params.get("kind", kind)
        scope = params.get("scope", scope)
        at = params.get("at", at)
        limit = int(params.get("limit", limit))
        text = str(params.get("text", "") or "").strip().lower()
        subject = params.get("subject")
        predicate = params.get("predicate")

        results = []
        for item in self.all(kind=kind, scope=scope):
            if at and not item.is_current(at):
                continue
            if subject is not None and item.subject != subject:
                continue
            if predicate is not None and item.predicate != predicate:
                continue
            if text and not self._matches(item, text):
                continue
            results.append(item)
        results.sort(key=lambda item: (item.confidence, item.created_at), reverse=True)
        return results[:limit]

    @staticmethod
    def _matches(item: MemoryItem, needle: str) -> bool:
        haystack = " ".join(
            str(value)
            for value in (
                item.text,
                item.subject,
                item.predicate,
                item.object,
                item.data,
            )
            if value
        ).lower()
        return needle in haystack

    def count(self, kind: Optional[str] = None, scope: Optional[str] = None) -> int:
        return len(self.all(kind=kind, scope=scope))

    def update(self, item: MemoryItem) -> bool:
        if not self.get(item.id):
            return False
        self.write(item)
        return True

    def stats(self) -> Dict[str, Any]:
        items = self.all()
        kinds: Dict[str, int] = {}
        scopes: Dict[str, int] = {}
        for item in items:
            kinds[item.kind] = kinds.get(item.kind, 0) + 1
            scopes[item.scope] = scopes.get(item.scope, 0) + 1
        return {"backend": self.name, "count": len(items), "kinds": kinds, "scopes": scopes}
