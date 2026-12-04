"""检查点与副作用台账。

两个不同的东西，别混：
- **检查点**：每步成功后的状态快照，用于「崩溃后从下一步继续」；
- **副作用台账**：有副作用节点在执行**前**先记 intent、执行后记 done。
  崩溃若发生在「副作用已完成、检查点还没落盘」之间，resume 看到 intent 就
  跳过该步并标记 ``unverified``，宁可少做一次也不重复做。

代价说清：这个策略是**至多一次**（at-most-once）而非恰好一次。真正的恰好一次
需要副作用方支持幂等键；``effect_key`` 已按 ``node#step`` 生成，外部系统可用它去重。
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..kernel.errors import CheckpointError

SCHEMA = 1


@dataclass
class Checkpoint:
    thread_id: str
    step: int
    next_node: Optional[str]
    state: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "running"  # running / interrupted / failed / finished
    error: str = ""
    updated_at: float = field(default_factory=time.time)
    schema: int = SCHEMA

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "thread_id": self.thread_id,
            "step": self.step,
            "next_node": self.next_node,
            "state": self.state,
            "history": self.history,
            "status": self.status,
            "error": self.error,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Checkpoint":
        version = int(data.get("schema", 0) or 0)
        if version > SCHEMA:
            raise CheckpointError(
                f"检查点版本 {version} 高于当前支持的 {SCHEMA}，请升级 peasy-ai"
            )
        return cls(
            thread_id=str(data.get("thread_id", "")),
            step=int(data.get("step", 0) or 0),
            next_node=data.get("next_node"),
            state=dict(data.get("state") or {}),
            history=list(data.get("history") or []),
            status=str(data.get("status", "running")),
            error=str(data.get("error", "")),
            updated_at=float(data.get("updated_at", 0) or 0),
            schema=version or SCHEMA,
        )


class CheckpointStore:
    name = "base"

    def save(self, checkpoint: Checkpoint) -> None:  # pragma: no cover - 抽象
        raise NotImplementedError

    def load(self, thread_id: str) -> Optional[Checkpoint]:  # pragma: no cover
        raise NotImplementedError

    def threads(self) -> List[str]:  # pragma: no cover
        return []

    def delete(self, thread_id: str) -> bool:  # pragma: no cover
        return False

    # P0 契约（kernel.contracts.CheckpointStore）兼容层 -----------------
    # 老接口是「按 step 存取」，新实现只保留最新快照；因此 step 不匹配时返回 None，
    # 而不是伪造一个旧快照。
    def put(self, thread_id: str, step: int, state: dict) -> str:
        self.save(Checkpoint(thread_id, int(step), None, dict(state), [], "running"))
        return f"{thread_id}:{step}"

    def get(self, thread_id: str, step: Optional[int] = None) -> Optional[dict]:
        checkpoint = self.load(thread_id)
        if checkpoint is None:
            return None
        if step is not None and int(step) != checkpoint.step:
            return None
        return checkpoint.state

    def list(self, thread_id: str) -> List[int]:
        checkpoint = self.load(thread_id)
        return [checkpoint.step] if checkpoint else []

    def clear(self, thread_id: str) -> bool:
        return self.delete(thread_id)

    # 副作用台账 ------------------------------------------------------
    def effect_intent(self, thread_id: str, key: str) -> None:
        raise NotImplementedError

    def effect_done(self, thread_id: str, key: str) -> None:
        raise NotImplementedError

    def effect_state(self, thread_id: str, key: str) -> str:
        """返回 ``none`` / ``intent`` / ``done``。"""
        raise NotImplementedError


class _EffectMixin:
    """把 (intent/done) 记在与检查点同源的字典里，两个后端复用同一套语义。"""

    def _effects_of(self, thread_id: str) -> Dict[str, str]:
        raise NotImplementedError

    def effect_intent(self, thread_id: str, key: str) -> None:
        self._effects_of(thread_id)[key] = "intent"

    def effect_done(self, thread_id: str, key: str) -> None:
        self._effects_of(thread_id)[key] = "done"

    def effect_state(self, thread_id: str, key: str) -> str:
        return self._effects_of(thread_id).get(key, "none")


class MemoryCheckpointStore(_EffectMixin, CheckpointStore):
    name = "memory"

    def __init__(self, config: Optional[dict] = None) -> None:
        self.config = dict(config or {})
        self._data: Dict[str, Checkpoint] = {}
        self._steps: Dict[str, Dict[int, dict]] = {}
        self._effects: Dict[str, Dict[str, str]] = {}
        self._lock = threading.Lock()

    def save(self, checkpoint: Checkpoint) -> None:
        with self._lock:
            self._data[checkpoint.thread_id] = Checkpoint.from_dict(checkpoint.to_dict())

    def load(self, thread_id: str) -> Optional[Checkpoint]:
        with self._lock:
            found = self._data.get(thread_id)
            return Checkpoint.from_dict(found.to_dict()) if found else None

    def threads(self) -> List[str]:
        with self._lock:
            return sorted(self._data)

    def delete(self, thread_id: str) -> bool:
        with self._lock:
            self._effects.pop(thread_id, None)
            self._steps.pop(thread_id, None)
            return self._data.pop(thread_id, None) is not None

    # P0 契约：按 step 存取的旧接口，保留多步快照
    def put(self, thread_id: str, step: int, state: dict) -> str:
        with self._lock:
            self._steps.setdefault(thread_id, {})[int(step)] = copy.deepcopy(state)
        self.save(Checkpoint(thread_id, int(step), None, dict(state), [], "running"))
        return f"{thread_id}:{step}"

    def get(self, thread_id: str, step: Optional[int] = None) -> Optional[dict]:
        if step is None:
            checkpoint = self.load(thread_id)
            return checkpoint.state if checkpoint else None
        with self._lock:
            found = self._steps.get(thread_id, {}).get(int(step))
            return copy.deepcopy(found) if found is not None else None

    def list(self, thread_id: str) -> List[int]:
        with self._lock:
            steps = set(self._steps.get(thread_id, {}))
            found = self._data.get(thread_id)
        if found is not None:
            steps.add(found.step)
        return sorted(steps)

    def _effects_of(self, thread_id: str) -> Dict[str, str]:
        return self._effects.setdefault(thread_id, {})


class JsonCheckpointStore(_EffectMixin, CheckpointStore):
    """一个 thread 一个文件，原子写；副作用台账同文件内。"""

    name = "json"

    def __init__(self, config: Optional[dict] = None) -> None:
        cfg = dict(config or {})
        self.dir = Path(str(cfg.get("dir") or ".peasy/runs")).expanduser()
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}

    def _path(self, thread_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(thread_id))
        return self.dir / f"{safe}.json"

    def _read(self, thread_id: str) -> Dict[str, Any]:
        path = self._path(thread_id)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CheckpointError(f"检查点损坏：{path}（{exc}）") from exc

    def _write(self, thread_id: str, payload: Dict[str, Any]) -> None:
        path = self._path(thread_id)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp, path)
        except OSError as exc:
            raise CheckpointError(f"检查点写入失败：{path}（{exc}）") from exc

    def save(self, checkpoint: Checkpoint) -> None:
        with self._lock:
            payload = self._read(checkpoint.thread_id)
            payload.update(checkpoint.to_dict())
            payload.setdefault("effects", {})
            self._write(checkpoint.thread_id, payload)

    def load(self, thread_id: str) -> Optional[Checkpoint]:
        with self._lock:
            payload = self._read(thread_id)
        if not payload:
            return None
        return Checkpoint.from_dict(payload)

    def threads(self) -> List[str]:
        if not self.dir.exists():
            return []
        return sorted(item.stem for item in self.dir.glob("*.json"))

    def delete(self, thread_id: str) -> bool:
        path = self._path(thread_id)
        with self._lock:
            if path.exists():
                path.unlink()
                return True
        return False

    def put(self, thread_id: str, step: int, state: dict) -> str:
        with self._lock:
            payload = self._read(thread_id)
            payload.setdefault("thread_id", thread_id)
            payload.setdefault("steps", {})[str(int(step))] = copy.deepcopy(state)
            payload.setdefault("step", int(step))
            self._write(thread_id, payload)
        return f"{thread_id}:{step}"

    def get(self, thread_id: str, step: Optional[int] = None) -> Optional[dict]:
        if step is None:
            checkpoint = self.load(thread_id)
            return checkpoint.state if checkpoint else None
        with self._lock:
            payload = self._read(thread_id)
        value = (payload.get("steps") or {}).get(str(int(step)))
        return copy.deepcopy(value) if value is not None else None

    def list(self, thread_id: str) -> List[int]:
        with self._lock:
            payload = self._read(thread_id)
        if not payload:
            return []
        steps = {int(key) for key in (payload.get("steps") or {})}
        steps.add(int(payload.get("step", 0) or 0))
        return sorted(steps)

    def _effects_of(self, thread_id: str) -> Dict[str, str]:
        with self._lock:
            payload = self._read(thread_id)
            effects = payload.get("effects")
            if not isinstance(effects, dict):
                effects = {}
            return effects

    def effect_intent(self, thread_id: str, key: str) -> None:
        with self._lock:
            payload = self._read(thread_id)
            effects = payload.setdefault("effects", {})
            effects[key] = "intent"
            self._write(thread_id, payload)

    def effect_done(self, thread_id: str, key: str) -> None:
        with self._lock:
            payload = self._read(thread_id)
            effects = payload.setdefault("effects", {})
            effects[key] = "done"
            self._write(thread_id, payload)


def create_store(backend: str, config: Optional[dict] = None) -> CheckpointStore:
    if backend == "memory":
        return MemoryCheckpointStore(config)
    if backend == "json":
        return JsonCheckpointStore(config)
    raise CheckpointError(f"未知检查点后端：{backend}；可用：memory / json")


__all__ = [
    "Checkpoint",
    "CheckpointStore",
    "JsonCheckpointStore",
    "MemoryCheckpointStore",
    "SCHEMA",
    "create_store",
]
