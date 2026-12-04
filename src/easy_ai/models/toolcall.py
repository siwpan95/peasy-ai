"""工具调用归一化：ToolSpec / OpenAI dict → 统一 ToolCall；流式参数累积。"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .types import ToolCall


def to_openai_tools(tools: Optional[List[Any]]) -> Optional[List[dict]]:
    if not tools:
        return None
    normalized = []
    for tool in tools:
        if isinstance(tool, dict):
            if tool.get("type") == "function" and "function" in tool:
                normalized.append(tool)
            elif "name" in tool:
                normalized.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool["name"],
                            "description": tool.get("description", ""),
                            "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                        },
                    }
                )
            continue
        spec = getattr(tool, "spec", tool)
        normalized.append(
            {
                "type": "function",
                "function": {
                    "name": getattr(spec, "name", ""),
                    "description": getattr(spec, "description", ""),
                    "parameters": getattr(spec, "parameters", {"type": "object", "properties": {}}),
                },
            }
        )
    return normalized or None


def parse_tool_calls(raw_calls: Optional[List[dict]]) -> List[ToolCall]:
    result: List[ToolCall] = []
    for index, raw in enumerate(raw_calls or []):
        function = raw.get("function") or {}
        arguments_text = function.get("arguments") or raw.get("arguments") or "{}"
        if isinstance(arguments_text, dict):
            arguments = arguments_text
            raw_text = json.dumps(arguments_text, ensure_ascii=False)
        else:
            raw_text = str(arguments_text)
            try:
                arguments = json.loads(raw_text) if raw_text.strip() else {}
            except json.JSONDecodeError:
                arguments = {}
        result.append(
            ToolCall(
                id=str(raw.get("id") or f"call_{index}"),
                name=str(function.get("name") or raw.get("name") or ""),
                arguments=arguments if isinstance(arguments, dict) else {},
                raw_arguments=raw_text,
            )
        )
    return result


class ToolCallAccumulator:
    """把流式 delta 里的 tool_calls 片段拼成完整调用。"""

    def __init__(self) -> None:
        self._slots: Dict[int, Dict[str, str]] = {}

    def feed(self, raw_calls: Optional[List[dict]]) -> None:
        for raw in raw_calls or []:
            index = int(raw.get("index", 0))
            slot = self._slots.setdefault(index, {"id": "", "name": "", "arguments": ""})
            if raw.get("id"):
                slot["id"] = str(raw["id"])
            function = raw.get("function") or {}
            if function.get("name"):
                slot["name"] = str(function["name"])
            if function.get("arguments"):
                slot["arguments"] += str(function["arguments"])

    def finish(self) -> List[ToolCall]:
        calls: List[ToolCall] = []
        for index in sorted(self._slots):
            slot = self._slots[index]
            raw_text = slot["arguments"] or "{}"
            try:
                arguments = json.loads(raw_text)
            except json.JSONDecodeError:
                arguments = {}
            calls.append(
                ToolCall(
                    id=slot["id"] or f"call_{index}",
                    name=slot["name"],
                    arguments=arguments if isinstance(arguments, dict) else {},
                    raw_arguments=raw_text,
                )
            )
        return calls

    def reset(self) -> None:
        self._slots.clear()
