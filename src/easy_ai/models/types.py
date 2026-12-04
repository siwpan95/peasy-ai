"""模型层公共类型：消息、请求、响应、用量。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Message:
    role: str = "user"  # system / developer / user / assistant / tool
    content: str = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            data["name"] = self.name
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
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


@dataclass
class ChatRequest:
    messages: List[Message] = field(default_factory=list)
    model: Optional[str] = None
    tools: Optional[List[Any]] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    response_format: Optional[dict] = None
    stream: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResponse:
    message: Message = field(default_factory=lambda: Message(role="assistant"))
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    finish_reason: str = "stop"
    raw: Optional[dict] = None


@dataclass
class ChatDelta:
    content: str = ""
    tool_call: Optional[dict] = None
    finish_reason: Optional[str] = None
