"""记忆层：工作 / 会话 / 情景 / 语义 / 程序 / 画像。

默认仍只启用会话记忆；其余层由 ``memory.*`` 配置与 ``features`` 控制。
"""
from __future__ import annotations

from typing import Any, Iterable

from .consolidate import Consolidator
from .episodic import EpisodicMemory
from .manager import MemoryManager
from .privacy import Privacy
from .procedural import ProceduralMemory
from .profile import ProfileMemory
from .semantic import SemanticMemory
from .session import SessionMemory
from .stores import BaseMemoryStore, JsonMemoryStore, SqliteMemoryStore, create_store
from .types import MemoryItem, utc_now
from .working import WorkingMemory


class NullMemory:
    name = "null"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def write(self, item: MemoryItem) -> str:
        return ""

    def search(self, query: Any) -> list[MemoryItem]:
        return []

    def forget(self, selector: Any) -> int:
        return 0

    def all(self) -> Iterable[MemoryItem]:
        return ()


__all__ = [
    "BaseMemoryStore",
    "Consolidator",
    "EpisodicMemory",
    "JsonMemoryStore",
    "MemoryItem",
    "MemoryManager",
    "NullMemory",
    "Privacy",
    "ProceduralMemory",
    "ProfileMemory",
    "SemanticMemory",
    "SessionMemory",
    "SqliteMemoryStore",
    "WorkingMemory",
    "create_store",
    "utc_now",
]
