"""记忆层：工作 / 会话 / 情景 / 语义 / 程序 / 画像。

P0 只提供 Null 实现；现有键值记忆仍在 ``easy_ai.ai.memory``，P2 迁移。
"""
from __future__ import annotations

from typing import Any, Iterable

from .types import MemoryItem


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


__all__ = ["MemoryItem", "NullMemory"]
