"""trace 上下文：父子 span、上下文管理器、结束即导出。

与 P0 的 ``Tracer`` 接口保持兼容（``start_span`` / ``end_span`` / ``span``），
新增 ``trace_id`` 透传与 ``capture`` 开关，便于把同一 trace 串起来。
"""
from __future__ import annotations

import contextlib
import uuid
from typing import Any, Dict, Iterator, List, Optional

from .exporters import NullExporter
from .types import Span


class Tracer:
    def __init__(self, exporter: Any = None, trace_id: Optional[str] = None) -> None:
        self.exporter = exporter or NullExporter()
        self.trace_id = trace_id or uuid.uuid4().hex
        self._stack: List[Span] = []

    # ------------------------------------------------------------------
    def start_span(self, name: str, kind: str = "step", **attributes: Any) -> Span:
        span = Span(
            name=name,
            kind=kind,
            trace_id=self.trace_id,
            parent_id=self._stack[-1].span_id if self._stack else None,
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
        except Exception:  # 导出失败不影响业务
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

    # ------------------------------------------------------------------
    def child(self, trace_id: str) -> "Tracer":
        """同一 trace 的另一个执行体（线程/任务）用它继续串。"""
        tracer = Tracer(self.exporter, trace_id=trace_id)
        tracer._stack = list(self._stack)
        return tracer

    def current(self) -> Optional[Span]:
        return self._stack[-1] if self._stack else None

    def open_spans(self) -> int:
        return len(self._stack)

    def describe(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "open_spans": len(self._stack),
            "exporter": getattr(self.exporter, "name", type(self.exporter).__name__),
        }


__all__ = ["Tracer"]
