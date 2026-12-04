"""可观测：span / trace / metrics / 脱敏 / 诊断。

P0 提供可用的 span 模型与 Null 导出器；JSONL / OTLP 在 P6 落地。
"""
from __future__ import annotations

import contextlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Optional


@dataclass
class Span:
    name: str
    kind: str = "step"  # invoke_agent / chat / execute_tool / retrieve / step
    trace_id: str = ""
    span_id: str = ""
    parent_id: Optional[str] = None
    start: float = 0.0
    end: Optional[float] = None
    status: str = "ok"
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: list = field(default_factory=list)

    def finish(self, status: str = "ok") -> "Span":
        self.status = status
        self.end = time.time()
        return self

    @property
    def duration_ms(self) -> float:
        if self.end is None:
            return 0.0
        return round((self.end - self.start) * 1000, 3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "start": self.start,
            "end": self.end,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": dict(self.attributes),
            "events": list(self.events),
        }


class NullExporter:
    name = "null"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def export(self, span: Span) -> None:
        return None


class Tracer:
    """最小 trace 上下文：父子 span + 结束导出。"""

    def __init__(self, exporter: Any = None, trace_id: Optional[str] = None) -> None:
        self.exporter = exporter or NullExporter()
        self.trace_id = trace_id or uuid.uuid4().hex
        self._stack: list = []

    def start_span(self, name: str, kind: str = "step", **attributes: Any) -> Span:
        span = Span(
            name=name,
            kind=kind,
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_id=self._stack[-1].span_id if self._stack else None,
            start=time.time(),
            attributes=dict(attributes),
        )
        self._stack.append(span)
        return span

    def end_span(self, span: Span, status: str = "ok") -> None:
        span.finish(status)
        if self._stack and self._stack[-1] is span:
            self._stack.pop()
        elif span in self._stack:
            self._stack.remove(span)
        try:
            self.exporter.export(span)
        except Exception:
            pass

    @contextlib.contextmanager
    def span(self, name: str, kind: str = "step", **attributes: Any) -> Iterator[Span]:
        current = self.start_span(name, kind, **attributes)
        try:
            yield current
        except Exception:
            self.end_span(current, status="error")
            raise
        else:
            self.end_span(current, status="ok")


__all__ = ["NullExporter", "Span", "Tracer"]
