"""记忆存储后端：json / sqlite。"""
from __future__ import annotations

from typing import Optional

from ...kernel.errors import ConfigError
from .base import BaseMemoryStore
from .json_store import JsonMemoryStore
from .sqlite_store import SqliteMemoryStore

STORES = {"json": JsonMemoryStore, "sqlite": SqliteMemoryStore}


def create_store(backend: str = "json", config: Optional[dict] = None) -> BaseMemoryStore:
    try:
        factory = STORES[backend]
    except KeyError as exc:
        raise ConfigError(f"未知记忆后端：{backend}；可用：{', '.join(sorted(STORES))}") from exc
    return factory(config or {})


__all__ = ["BaseMemoryStore", "JsonMemoryStore", "SqliteMemoryStore", "STORES", "create_store"]
