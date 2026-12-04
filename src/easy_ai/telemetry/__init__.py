"""可观测：span / trace / metrics / 脱敏 / 诊断。

默认关闭（``features.telemetry=false``），开启后默认导出到 ``.peasy/traces.jsonl``，
且**默认不采集内容**（提示词与模型输出只留长度），密钥类属性一律遮盖。
"""
from __future__ import annotations

from typing import Any, Optional

from ..kernel.config import Config
from .doctor import check_span, check_traces, summary
from .exporters import JsonlExporter, MemoryExporter, NullExporter, create_exporter
from .metrics import Metrics
from .redact import redact_attributes
from .tracer import Tracer
from .types import (
    GEN_AI_INPUT_TOKENS,
    GEN_AI_OPERATION,
    GEN_AI_OUTPUT_TOKENS,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_RESPONSE_MODEL,
    GEN_AI_SYSTEM,
    KINDS,
    REQUIRED_FOR_KIND,
    STATUSES,
    Span,
    new_id,
    usage_attributes,
)


def tracer_from_config(config: Optional[Any] = None, *, exporter: Optional[str] = None) -> Tracer:
    """按配置造 Tracer；``features.telemetry=false`` 时挂 Null 导出器。"""
    cfg = config if config is not None else Config.load()
    enabled = bool(cfg.get("features.telemetry", False))
    name = exporter or str(cfg.get("telemetry.exporter", "jsonl") or "jsonl")
    if not enabled:
        return Tracer(NullExporter())
    return Tracer(
        create_exporter(
            name,
            {
                "path": cfg.get("telemetry.path", ".peasy/traces.jsonl"),
                "capture_content": bool(cfg.get("telemetry.capture_content", False)),
                "max_value_chars": cfg.get("telemetry.max_value_chars", 512),
            },
        )
    )


__all__ = [
    "GEN_AI_INPUT_TOKENS",
    "GEN_AI_OPERATION",
    "GEN_AI_OUTPUT_TOKENS",
    "GEN_AI_REQUEST_MODEL",
    "GEN_AI_RESPONSE_MODEL",
    "GEN_AI_SYSTEM",
    "JsonlExporter",
    "KINDS",
    "MemoryExporter",
    "Metrics",
    "NullExporter",
    "REQUIRED_FOR_KIND",
    "STATUSES",
    "Span",
    "Tracer",
    "check_span",
    "check_traces",
    "create_exporter",
    "new_id",
    "redact_attributes",
    "summary",
    "tracer_from_config",
    "usage_attributes",
]
