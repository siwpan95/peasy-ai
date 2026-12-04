"""记忆管理器：装配五层 + 存储 + 巩固 + 隐私，并做旧数据迁移。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .consolidate import Consolidator
from .episodic import EpisodicMemory
from .privacy import Privacy
from .procedural import ProceduralMemory
from .profile import ProfileMemory
from .semantic import SemanticMemory
from .session import SessionMemory
from .stores import create_store
from .stores.base import BaseMemoryStore
from .types import MemoryItem, utc_now


class MemoryManager:
    def __init__(self, store: BaseMemoryStore, config: Optional[dict] = None) -> None:
        self.store = store
        self.config = dict(config or {})
        memory_cfg = self.config.get("memory", self.config) if isinstance(self.config, dict) else {}
        session_cfg = (memory_cfg or {}).get("session", {}) or {}
        semantic_cfg = (memory_cfg or {}).get("semantic", {}) or {}
        self.working_tokens = int((memory_cfg or {}).get("working_tokens", 4096) or 4096)
        self.session = SessionMemory(
            max_history=int(session_cfg.get("max_history", 10) or 10),
            ttl_minutes=int(session_cfg.get("ttl_minutes", 30) or 30),
        )
        self.episodic = EpisodicMemory(store)
        self.semantic = SemanticMemory(store, decay_days=int(semantic_cfg.get("decay_days", 90) or 90))
        self.procedural = ProceduralMemory(store)
        self.profile = ProfileMemory(store)
        self.consolidator = Consolidator(
            store,
            decay_days=int(semantic_cfg.get("decay_days", 90) or 90),
        )
        audit_path = ((memory_cfg or {}).get("audit", {}) or {}).get("path")
        self.privacy = Privacy(store, audit_path)

    # ------------------------------------------------------------------
    # 装配
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: Any) -> "MemoryManager":
        if hasattr(config, "get"):
            memory_cfg = config.get("memory", {}) or {}
        elif isinstance(config, dict):
            memory_cfg = config.get("memory", config)
        else:
            memory_cfg = {}
        store_cfg = dict((memory_cfg or {}).get("store", {}) or {})
        backend = str(store_cfg.get("backend") or (memory_cfg or {}).get("episodic", {}).get("store", "json"))
        path = store_cfg.get("path") or (
            ".peasy/memory.sqlite3" if backend == "sqlite" else ".peasy/memory.json"
        )
        store = create_store(backend, {"path": path})
        return cls(store, {"memory": memory_cfg})

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def write_episode(self, text: str, *, scope: str = "default", **kwargs) -> MemoryItem:
        return self.episodic.record(text, scope=scope, **kwargs)

    def write_fact(self, subject: str, predicate: str, object_value: str, *,
                   scope: str = "default", **kwargs) -> MemoryItem:
        return self.semantic.assert_fact(subject, predicate, object_value, scope=scope, **kwargs)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def search(
        self,
        query: str = "",
        *,
        kind: Optional[str] = None,
        scope: Optional[str] = None,
        limit: int = 10,
        at: Optional[str] = None,
    ) -> List[MemoryItem]:
        return self.store.search(query, kind=kind, scope=scope, limit=limit, at=at or utc_now())

    def timeline(self, scope: Optional[str] = None, limit: int = 20) -> List[MemoryItem]:
        return self.episodic.timeline(scope, limit)

    def facts(self, scope: Optional[str] = None) -> List[MemoryItem]:
        return self.semantic.facts(scope)

    # ------------------------------------------------------------------
    # 维护
    # ------------------------------------------------------------------
    def consolidate(self, scope: Optional[str] = None) -> dict:
        return self.consolidator.run(scope)

    def forget(self, selector) -> int:
        return self.privacy.forget(selector)

    def export(self, scope: Optional[str] = None) -> dict:
        return self.privacy.export(scope)

    def stats(self) -> dict:
        return self.store.stats()

    # ------------------------------------------------------------------
    # 旧记忆迁移
    # ------------------------------------------------------------------
    def import_legacy(self, path: str) -> Dict[str, int]:
        """迁移 1.x MemoryStore 的 JSON：问答与会话都按情景记忆保留。

        旧问答是「一个问题多个候选回答」，不是同一事实的冲突取值；
        因此不写入语义事实，避免被冲突消解误删。
        """
        source = Path(path).expanduser()
        payload = json.loads(source.read_text(encoding="utf-8"))
        episodes = 0
        for question, answers in (payload.get("memories") or {}).items():
            for answer in answers if isinstance(answers, list) else [answers]:
                self.episodic.record(
                    f"Q: {question}\nA: {answer}",
                    scope="legacy",
                    actor="legacy",
                    data={"question": str(question), "answer": str(answer)},
                )
                episodes += 1
        for session_id, turns in (payload.get("sessions") or {}).items():
            for turn in turns or []:
                if isinstance(turn, (list, tuple)) and len(turn) >= 2:
                    self.episodic.record(
                        f"user: {turn[0]}\nai: {turn[1]}",
                        scope=str(session_id),
                        actor="legacy",
                    )
                    episodes += 1
        return {"facts": 0, "episodes": episodes}
