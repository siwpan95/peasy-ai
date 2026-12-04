"""巩固与遗忘：去重、衰减、归档。不调用模型，规则可解释。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from .stores.base import BaseMemoryStore


class Consolidator:
    def __init__(self, store: BaseMemoryStore, decay_days: int = 90, min_confidence: float = 0.1) -> None:
        self.store = store
        self.decay_days = int(decay_days)
        self.min_confidence = float(min_confidence)

    def run(self, scope: Optional[str] = None) -> dict:
        removed = self._dedupe_episodic(scope)
        decayed = self._decay_semantic(scope)
        return {
            "deduped": removed,
            "decayed": decayed,
            "stats": self.store.stats(),
        }

    def _dedupe_episodic(self, scope: Optional[str]) -> int:
        seen = {}
        removed = 0
        for item in self.store.all(kind="episodic", scope=scope):
            key = (item.scope, item.text.strip())
            if not item.text.strip():
                continue
            if key in seen:
                # 保留较新的，删除旧的
                self.store.forget({"ids": [item.id]})
                removed += 1
            else:
                seen[key] = item.id
        return removed

    def _decay_semantic(self, scope: Optional[str]) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.decay_days)
        changed = 0
        for item in self.store.all(kind="semantic", scope=scope):
            if item.valid_to is not None:
                continue
            try:
                created = datetime.strptime(item.created_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if created < cutoff and item.confidence > self.min_confidence:
                item.confidence = max(self.min_confidence, round(item.confidence * 0.9, 4))
                self.store.write(item)
                changed += 1
        return changed
