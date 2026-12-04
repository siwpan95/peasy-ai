"""调度器：单线程、可注入时钟、按 ``tick`` 驱动。

为什么不内置后台线程：
- 测试要确定性——用注入的 ``clock`` 就能把「一小时后」瞬间跳到；
- 部署侧线程模型各不相同（CLI / asyncio / WSGI），库不该替用户决定；
- ``tick`` 返回执行结果，调用方愿意起线程就自己起。
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

_log = logging.getLogger(__name__)


@dataclass
class Job:
    name: str
    every_s: float
    fn: Callable[[], Any]
    next_at: float
    runs: int = 0
    failures: int = 0
    enabled: bool = True
    last_error: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "every_s": self.every_s,
            "next_at": self.next_at,
            "runs": self.runs,
            "failures": self.failures,
            "enabled": self.enabled,
            "last_error": self.last_error,
        }


class Scheduler:
    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self.clock = clock
        self._jobs: Dict[str, Job] = {}

    # ------------------------------------------------------------------
    def every(self, seconds: float, fn: Callable[[], Any], *, name: Optional[str] = None) -> Job:
        interval = float(seconds)
        if interval <= 0:
            raise ValueError("间隔必须为正数")
        job_name = name or getattr(fn, "__name__", "job")
        job = Job(name=job_name, every_s=interval, fn=fn, next_at=self.clock() + interval)
        self._jobs[job.name] = job
        return job

    def cancel(self, name: str) -> bool:
        return self._jobs.pop(name, None) is not None

    def jobs(self) -> List[Dict[str, Any]]:
        return [job.to_dict() for job in sorted(self._jobs.values(), key=lambda item: item.next_at)]

    def due(self, now: Optional[float] = None) -> List[Job]:
        moment = float(now if now is not None else self.clock())
        return [
            job
            for job in sorted(self._jobs.values(), key=lambda item: item.next_at)
            if job.enabled and job.next_at <= moment
        ]

    # ------------------------------------------------------------------
    def tick(self, now: Optional[float] = None, *, limit: int = 10) -> List[Dict[str, Any]]:
        moment = float(now if now is not None else self.clock())
        results: List[Dict[str, Any]] = []
        for job in self.due(moment)[: max(1, limit)]:
            try:
                value = job.fn()
                ok, error = True, ""
            except Exception as exc:  # 单个任务失败不影响其它任务
                value = None
                ok, error = False, str(exc)
                job.failures += 1
                job.last_error = error
                _log.warning("调度任务失败 %s：%s", job.name, exc)
            job.runs += 1
            job.next_at = moment + job.every_s
            results.append(
                {
                    "job": job.name,
                    "ok": ok,
                    "error": error,
                    "value": value,
                    "runs": job.runs,
                    "next_at": job.next_at,
                }
            )
        return results


__all__ = ["Job", "Scheduler"]
