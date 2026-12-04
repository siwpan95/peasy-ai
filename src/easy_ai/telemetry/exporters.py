"""span 导出：null / jsonl / memory。

默认 ``jsonl``。内容捕获默认关（``capture_content=false``）：推理内容属用户数据，
要开得显式打开，且仍会过一遍密钥遮盖。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from .redact import redact_attributes
from .types import Span


class NullExporter:
    name = "null"

    def __init__(self, config: Optional[dict] = None) -> None:
        self.config = dict(config or {})

    def export(self, span: Span) -> None:
        return None

    def close(self) -> None:
        return None


class MemoryExporter:
    """测试与 ``trace`` 命令用：留在内存里，可枚举、可校验。"""

    name = "memory"

    def __init__(self, config: Optional[dict] = None) -> None:
        self.config = dict(config or {})
        self.spans: List[Span] = []

    def export(self, span: Span) -> None:
        self.spans.append(span)

    def all(self) -> List[Span]:
        return list(self.spans)

    def clear(self) -> None:
        self.spans.clear()

    def close(self) -> None:
        return None


class JsonlExporter:
    name = "jsonl"

    def __init__(self, config: Optional[dict] = None) -> None:
        cfg = dict(config or {})
        self.path = Path(str(cfg.get("path") or ".peasy/traces.jsonl")).expanduser()
        self.capture_content = bool(cfg.get("capture_content", False))
        self.max_value_chars = int(cfg.get("max_value_chars", 512) or 512)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def export(self, span: Span) -> None:
        record = span.to_dict()
        record["attributes"] = redact_attributes(
            record.get("attributes") or {},
            capture_content=self.capture_content,
            max_value_chars=self.max_value_chars,
        )
        if not self.capture_content:
            record["events"] = [
                {
                    "name": event.get("name", ""),
                    "time": event.get("time"),
                    "attributes": redact_attributes(
                        event.get("attributes") or {}, capture_content=False, max_value_chars=120
                    ),
                }
                for event in record.get("events") or []
            ]
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            # 可观测性不能反过来把主流程打挂
            return None

    def close(self) -> None:
        return None


def create_exporter(name: str, config: Optional[dict] = None) -> Any:
    target = str(name or "null").lower()
    if target == "null":
        return NullExporter(config)
    if target == "jsonl":
        return JsonlExporter(config)
    if target == "memory":
        return MemoryExporter(config)
    raise ValueError(f"未知 exporter：{name}；可用 null / jsonl / memory")


__all__ = ["JsonlExporter", "MemoryExporter", "NullExporter", "create_exporter"]
