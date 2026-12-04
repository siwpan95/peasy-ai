"""模型层公共类型：消息、工具调用、请求、响应、用量。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolCall:
    id: str = ""
    name: str = ""
    arguments: Dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.raw_arguments or _json_dumps(self.arguments),
            },
        }


def _json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)


@dataclass
class Message:
    role: str = "user"  # system / developer / user / assistant / tool
    content: str = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            data["name"] = self.name
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            data["tool_calls"] = self.tool_calls
        return data


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0

    def __post_init__(self) -> None:
        if not self.total_tokens:
            self.total_tokens = self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost": round(self.cost, 6),
        }


@dataclass
class ChatRequest:
    messages: List[Message] = field(default_factory=list)
    model: Optional[str] = None
    tools: Optional[List[Any]] = None
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: Optional[int] = None
    response_format: Optional[dict] = None
    stream: bool = False
    stop: Optional[List[str]] = None
    seed: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResponse:
    message: Message = field(default_factory=lambda: Message(role="assistant"))
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    finish_reason: str = "stop"
    tool_calls: List[ToolCall] = field(default_factory=list)
    raw: Optional[dict] = None


@dataclass
class ChatDelta:
    content: str = ""
    tool_call: Optional[dict] = None
    finish_reason: Optional[str] = None
