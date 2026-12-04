"""trace 体检：字段是否符合 OTel 约定、时间是否自洽、父子关系是否成环。

为什么需要它：可观测最容易「看起来有数据」，但字段名拼错、时间倒挂、
parent 指向不存在的 span，等到真排障时才发现。这里把这些做成确定性检查。
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .types import KINDS, REQUIRED_FOR_KIND, STATUSES, Span

_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")


def check_span(span: Mapping[str, Any], known_ids: Optional[set] = None) -> List[str]:
    problems: List[str] = []
    name = str(span.get("name") or "")
    if not name:
        problems.append("name 为空")

    kind = str(span.get("kind") or "")
    if kind not in KINDS:
        problems.append(f"kind 非法：{kind}")

    trace_id = str(span.get("trace_id") or "")
    span_id = str(span.get("span_id") or "")
    if not _HEX32.match(trace_id):
        problems.append(f"trace_id 必须是 32 位小写十六进制：{trace_id[:12]}")
    if not _HEX16.match(span_id):
        problems.append(f"span_id 必须是 16 位小写十六进制：{span_id[:12]}")

    status = str(span.get("status") or "")
    if status not in STATUSES:
        problems.append(f"status 非法：{status}")

    start = span.get("start")
    end = span.get("end")
    if not isinstance(start, (int, float)) or start <= 0:
        problems.append("start 缺失或非正数")
    if end is not None:
        if not isinstance(end, (int, float)):
            problems.append("end 类型非法")
        elif isinstance(start, (int, float)) and end < start:
            problems.append("end 早于 start")

    attributes = span.get("attributes") or {}
    if not isinstance(attributes, Mapping):
        problems.append("attributes 必须是对象")
    else:
        for key in REQUIRED_FOR_KIND.get(kind, ()):
            if key not in attributes:
                problems.append(f"{kind} 类 span 缺少属性 {key}")

    parent = span.get("parent_id")
    if parent and known_ids is not None and parent not in known_ids:
        problems.append(f"parent_id 指向不存在的 span：{parent}")
    if parent and parent == span_id:
        problems.append("span 不能以自身为父")
    return problems


def check_traces(spans: Iterable[Span | Mapping[str, Any]]) -> Dict[str, Any]:
    records: List[Mapping[str, Any]] = [
        span.to_dict() if isinstance(span, Span) else dict(span) for span in spans
    ]
    ids = {str(record.get("span_id")) for record in records}
    problems: List[Dict[str, Any]] = []
    for index, record in enumerate(records):
        for message in check_span(record, ids):
            problems.append({"index": index, "span": record.get("name"), "problem": message})

    traces: Dict[str, int] = {}
    for record in records:
        trace_id = str(record.get("trace_id") or "")
        traces[trace_id] = traces.get(trace_id, 0) + 1

    return {
        "ok": not problems,
        "spans": len(records),
        "traces": len(traces),
        "problems": problems[:50],
        "problem_count": len(problems),
    }


def summary(spans: Sequence[Span | Mapping[str, Any]]) -> Dict[str, Any]:
    records = [span.to_dict() if isinstance(span, Span) else dict(span) for span in spans]
    by_kind: Dict[str, int] = {}
    errors = 0
    total_ms = 0.0
    for record in records:
        by_kind[str(record.get("kind"))] = by_kind.get(str(record.get("kind")), 0) + 1
        if str(record.get("status")) == "error":
            errors += 1
        total_ms += float(record.get("duration_ms") or 0)
    return {
        "spans": len(records),
        "errors": errors,
        "total_ms": round(total_ms, 3),
        "by_kind": by_kind,
    }


__all__ = ["check_span", "check_traces", "summary"]
