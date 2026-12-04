"""轻量事件总线：同步优先，异步处理器投递到线程池，异常不打断主流程。"""
from __future__ import annotations

import asyncio
import fnmatch
import inspect
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    topic: str
    payload: Dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


Handler = Callable[[Event], Any]


class EventBus:
    """主题通配（``model.*``）+ 优先级 + 异常隔离。"""

    def __init__(self, max_workers: int = 2) -> None:
        self._handlers: Dict[str, List[tuple[int, Handler]]] = {}
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="peasy-event"
        )
        self._closed = False

    def on(self, topic: str, handler: Handler, *, priority: int = 50) -> Handler:
        if not callable(handler):
            raise TypeError("handler 必须可调用")
        with self._lock:
            self._handlers.setdefault(topic, []).append((int(priority), handler))
            self._handlers[topic].sort(key=lambda pair: pair[0])
        return handler

    def off(self, topic: str, handler: Handler) -> bool:
        with self._lock:
            pairs = self._handlers.get(topic, [])
            for index, (_, existing) in enumerate(pairs):
                if existing is handler:
                    pairs.pop(index)
                    return True
        return False

    def emit(self, topic: str, payload: Optional[dict] = None, *, critical: bool = False) -> int:
        """同步派发给匹配的处理器；返回处理器数量。"""
        if self._closed:
            return 0
        event = Event(topic=topic, payload=dict(payload or {}))
        matched: List[tuple[int, Handler]] = []
        with self._lock:
            for pattern, pairs in self._handlers.items():
                if fnmatch.fnmatchcase(topic, pattern):
                    matched.extend(pairs)
        matched.sort(key=lambda pair: pair[0])
        for _, handler in matched:
            try:
                result = handler(event)
                if inspect.isawaitable(result):
                    self._submit(result)
            except Exception as exc:
                if critical:
                    raise
                _log.warning("事件处理器失败 %s：%s", topic, exc)
        return len(matched)

    def _submit(self, awaitable: Any) -> None:
        def runner() -> None:
            try:
                asyncio.run(awaitable)
            except Exception as exc:  # pragma: no cover - 异步异常
                _log.warning("异步事件处理器失败：%s", exc)

        self._executor.submit(runner)

    def close(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __repr__(self) -> str:
        return f"<EventBus topics={len(self._handlers)}>"
