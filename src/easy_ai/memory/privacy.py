"""隐私：导出、删除、保留期、审计。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .stores.base import BaseMemoryStore
from .types import utc_now


class Privacy:
    def __init__(self, store: BaseMemoryStore, audit_path: Optional[str] = None) -> None:
        self.store = store
        self.audit_path = Path(audit_path).expanduser() if audit_path else None

    def export(self, scope: Optional[str] = None) -> Dict[str, Any]:
        items = self.store.all(scope=scope)
        return {
            "version": 1,
            "exported_at": utc_now(),
            "scope": scope or "*",
            "count": len(items),
            "items": [item.to_dict() for item in items],
        }

    def forget(self, selector: Union[dict, str, list]) -> int:
        count = self.store.forget(selector)
        if count:
            self._audit("forget", count, selector)
        return count

    def retention(self, days: int, *, scope: Optional[str] = None) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(days))).strftime("%Y-%m-%dT%H:%M:%SZ")
        selector: Dict[str, Any] = {"before": cutoff}
        if scope:
            selector["scope"] = scope
        count = self.store.forget(selector)
        if count:
            self._audit("retention", count, {"before": cutoff, "scope": scope})
        return count

    def _audit(self, action: str, count: int, selector: Any) -> None:
        if not self.audit_path:
            return
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": utc_now(),
            "action": action,
            "count": count,
            "selector": _safe_selector(selector),
        }
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _safe_selector(selector: Any) -> Any:
    """审计只记选择条件，不记记忆正文。"""
    if isinstance(selector, dict):
        return {key: value for key, value in selector.items() if key != "text"}
    if isinstance(selector, str):
        return {"id": selector}
    if isinstance(selector, (list, tuple, set)):
        return {"ids": sorted(selector)}
    return {}
