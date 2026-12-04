"""指标：计数器 + 计时分布（p50 / p95 / max）。

不引第三方：留最近 N 个样本算分位，够用且确定。
分位算法用「最近秩」：排序后取 ceil(p*n)-1，n 很小时不会给出 0 这种假精度。
"""
from __future__ import annotations

import math
import threading
from collections import deque
from typing import Any, Deque, Dict, Iterable, List, Optional


class Metrics:
    def __init__(self, *, window: int = 512) -> None:
        self.window = max(16, int(window))
        self._counters: Dict[str, float] = {}
        self._timings: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def inc(self, name: str, value: float = 1.0) -> float:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0.0) + float(value)
            return self._counters[name]

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            series = self._timings.setdefault(name, deque(maxlen=self.window))
            series.append(float(value))

    def timer(self, name: str):
        return _Timer(self, name)

    # ------------------------------------------------------------------
    def counters(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._counters)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            counters = dict(self._counters)
            timings = {name: list(values) for name, values in self._timings.items()}
        return {
            "counters": counters,
            "timings": {name: _summarize(values) for name, values in timings.items()},
        }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._timings.clear()


class _Timer:
    def __init__(self, metrics: Metrics, name: str) -> None:
        self.metrics = metrics
        self.name = name
        self._start = 0.0

    def __enter__(self) -> "_Timer":
        import time

        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        import time

        self.metrics.observe(self.name, (time.perf_counter() - self._start) * 1000)


def _summarize(values: Iterable[float]) -> Dict[str, float]:
    data = sorted(float(item) for item in values)
    if not data:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "count": len(data),
        "p50": round(_percentile(data, 0.5), 3),
        "p95": round(_percentile(data, 0.95), 3),
        "max": round(data[-1], 3),
        "mean": round(sum(data) / len(data), 3),
    }


def _percentile(sorted_values: List[float], p: float) -> float:
    index = max(0, math.ceil(p * len(sorted_values)) - 1)
    return sorted_values[min(index, len(sorted_values) - 1)]


__all__ = ["Metrics"]
