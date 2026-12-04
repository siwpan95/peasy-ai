"""编排层：图、检查点、运行时、Agent、多智能体、调度。

P0 先落地检查点最简实现；图执行器在 P5 提供。
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional


class MemoryCheckpointStore:
    """进程内检查点：按 thread_id 保存每步快照，便于测试与恢复语义验证。"""

    name = "memory"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})
        self._data: Dict[str, Dict[int, dict]] = {}

    def put(self, thread_id: str, step: int, state: dict) -> str:
        self._data.setdefault(thread_id, {})[int(step)] = copy.deepcopy(state)
        return f"{thread_id}:{step}"

    def get(self, thread_id: str, step: Optional[int] = None) -> Optional[dict]:
        snapshots = self._data.get(thread_id, {})
        if not snapshots:
            return None
        if step is None:
            step = max(snapshots)
        snapshot = snapshots.get(int(step))
        return copy.deepcopy(snapshot) if snapshot is not None else None

    def list(self, thread_id: str) -> List[int]:
        return sorted(self._data.get(thread_id, {}))

    def clear(self, thread_id: str) -> None:
        self._data.pop(thread_id, None)


__all__ = ["MemoryCheckpointStore"]
