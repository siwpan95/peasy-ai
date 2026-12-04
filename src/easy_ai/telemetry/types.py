"""Span 数据模型 + OTel GenAI 属性约定（子集）。

只实现「能对齐 OpenTelemetry 字段」的部分：trace_id / span_id / parent / 起止时间 /
status / attributes / events，外加 GenAI 约定的几个属性名。不引入 opentelemetry-sdk
—— 零依赖是底线，导出交给 exporter。
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

KINDS = ("chat", "execute_tool", "retrieve", "invoke_agent", "step", "embed")
STATUSES = ("ok", "error", "unset")

# OTel GenAI 语义约定（子集）：属性名集中在这里，避免各处手写字符串写错
GEN_AI_OPERATION = "gen_ai.operation.name"
GEN_AI_SYSTEM = "gen_ai.system"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"

REQUIRED_FOR_KIND = {
    "chat": (GEN_AI_OPERATION, GEN_AI_SYSTEM),
    "execute_tool": ("tool.name",),
    "retrieve": ("retrieval.query",),
    "invoke_agent": ("agent.name",),
}


def new_id(length: int = 16) -> str:
    return uuid.uuid4().hex[:length]


@dataclass
class Span:
    name: str
    kind: str = "step"
    trace_id: str = ""
    span_id: str = ""
    parent_id: Optional[str] = None
    start: float = 0.0
    end: Optional[float] = None
    status: str = "ok"
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.trace_id:
            self.trace_id = new_id(32)
        if not self.span_id:
            self.span_id = new_id(16)
        if not self.start:
            self.start = time.time()

    # ------------------------------------------------------------------
    def set(self, **attributes: Any) -> "Span":
        self.attributes.update(attributes)
        return self

    def add_event(self, name: str, **attributes: Any) -> "Span":
        self.events.append({"name": name, "time": time.time(), "attributes": dict(attributes)})
        return self

    def finish(self, status: str = "ok") -> "Span":
        self.status = status if status in STATUSES else "error"
        self.end = time.time()
        return self

    @property
    def duration_ms(self) -> float:
        if self.end is None:
            return 0.0
        return round((self.end - self.start) * 1000, 3)

    # ------------------------------------------------------------------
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

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Span":
        return cls(
            name=str(data.get("name") or ""),
            kind=str(data.get("kind") or "step"),
            trace_id=str(data.get("trace_id") or ""),
            span_id=str(data.get("span_id") or ""),
            parent_id=data.get("parent_id"),
            start=float(data.get("start") or 0.0),
            end=float(data["end"]) if data.get("end") is not None else None,
            status=str(data.get("status") or "ok"),
            attributes=dict(data.get("attributes") or {}),
            events=list(data.get("events") or []),
        )


def usage_attributes(usage: Any) -> Dict[str, int]:
    """把 ``Usage``（模型层）投影成 OTel 属性，缺失项不编造。"""
    if usage is None:
        return {}
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    result: Dict[str, int] = {}
    if isinstance(prompt, int) and prompt:
        result[GEN_AI_INPUT_TOKENS] = prompt
    if isinstance(completion, int) and completion:
        result[GEN_AI_OUTPUT_TOKENS] = completion
    return result


__all__ = [
    "GEN_AI_INPUT_TOKENS",
    "GEN_AI_OPERATION",
    "GEN_AI_OUTPUT_TOKENS",
    "GEN_AI_REQUEST_MODEL",
    "GEN_AI_RESPONSE_MODEL",
    "GEN_AI_SYSTEM",
    "KINDS",
    "REQUIRED_FOR_KIND",
    "STATUSES",
    "Span",
    "new_id",
    "usage_attributes",
]
