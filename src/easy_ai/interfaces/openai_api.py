"""OpenAI 兼容映射：`/v1/chat/completions`、`/v1/models`、`/v1/embeddings`。

只做「协议形状」的翻译，不做语义加工：
- 请求里的未知字段忽略（OpenAI 客户端会带一堆可选字段）；
- ``content`` 既接受字符串也接受 parts 数组（只取 text part）；
- 响应固定 ``object: chat.completion``，流式固定 ``chat.completion.chunk``。
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..models.types import ChatDelta, ChatRequest, ChatResponse, Message, Usage


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") in ("text", "input_text") and "text" in item:
                    parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(content)


def to_chat_request(payload: Mapping[str, Any]) -> ChatRequest:
    if not isinstance(payload, Mapping):
        raise ValueError("请求体必须是 JSON 对象")
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages 必须是非空数组")

    messages: List[Message] = []
    for index, item in enumerate(raw_messages):
        if not isinstance(item, Mapping):
            raise ValueError(f"messages[{index}] 必须是对象")
        role = str(item.get("role") or "user")
        messages.append(
            Message(
                role=role,
                content=_text_of(item.get("content")),
                name=str(item["name"]) if item.get("name") else None,
                tool_call_id=str(item["tool_call_id"]) if item.get("tool_call_id") else None,
                tool_calls=list(item.get("tool_calls") or []),
            )
        )

    tools = payload.get("tools")
    response_format = payload.get("response_format")
    stop = payload.get("stop")
    return ChatRequest(
        messages=messages,
        model=str(payload["model"]) if payload.get("model") else None,
        tools=list(tools) if isinstance(tools, list) else None,
        temperature=float(payload.get("temperature", 0.7) or 0.0),
        top_p=float(payload.get("top_p", 1.0) or 1.0),
        max_tokens=int(payload["max_tokens"]) if payload.get("max_tokens") else None,
        response_format=dict(response_format) if isinstance(response_format, Mapping) else None,
        stream=bool(payload.get("stream", False)),
        stop=[str(item) for item in stop] if isinstance(stop, list) else ([str(stop)] if stop else None),
        seed=int(payload["seed"]) if payload.get("seed") is not None else None,
        metadata={"request_id": str(payload.get("user") or "")[:64]},
    )


# ----------------------------------------------------------------------
def usage_payload(usage: Optional[Usage]) -> Dict[str, int]:
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": int(usage.prompt_tokens),
        "completion_tokens": int(usage.completion_tokens),
        "total_tokens": int(usage.total_tokens or usage.prompt_tokens + usage.completion_tokens),
    }


def to_openai_response(
    response: ChatResponse,
    *,
    model: str = "",
    request_id: Optional[str] = None,
    created: Optional[int] = None,
) -> Dict[str, Any]:
    message: Dict[str, Any] = {"role": "assistant", "content": response.message.content or ""}
    if response.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in response.tool_calls
        ]
    payload = {
        "id": request_id or f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(created if created is not None else time.time()),
        "model": model or response.model or "peasy",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": response.finish_reason or "stop",
            }
        ],
        "usage": usage_payload(response.usage),
    }
    # 暴露回复来源，区分「规则命中」与「模型生成」（2026-12-07）。
    # OpenAI 兼容客户端会忽略未知字段，故用 x_ 前缀放在顶层。
    # 优先 source（pipeline 判定的规则/兜底/记忆），其次 provider（模型名）。
    _raw = response.raw or {}
    source = _raw.get("source") or _raw.get("provider")
    if source:
        payload["x_source"] = source
    return payload


def chunk_payload(
    delta: ChatDelta,
    *,
    chunk_id: str,
    created: int,
    model: str,
    first: bool = False,
    finish_reason: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"content": delta.content or ""}
    if first:
        payload["role"] = "assistant"
    if delta.tool_call:
        payload["tool_calls"] = [delta.tool_call]
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": payload,
                "finish_reason": finish_reason or delta.finish_reason,
            }
        ],
    }


def models_payload(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    data = []
    for row in rows:
        data.append(
            {
                "id": str(row.get("model") or row.get("name")),
                "object": "model",
                "created": 0,
                "owned_by": str(row.get("name") or "peasy"),
                "capabilities": row.get("capabilities") or {},
                "available": bool(row.get("available", True)),
            }
        )
    return {"object": "list", "data": data}


def parse_embeddings(payload: Mapping[str, Any]) -> List[str]:
    value = payload.get("input")
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        texts: List[str] = []
        for item in value:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, list):
                texts.append("".join(str(part) for part in item if isinstance(part, str)))
            else:
                raise ValueError("input 数组元素必须是字符串或 token 数组")
        if not texts:
            raise ValueError("input 不能为空数组")
        return texts
    raise ValueError("input 必须是字符串或数组")


def embeddings_payload(vectors: Iterable[Sequence[float]], *, model: str) -> Dict[str, Any]:
    data = [
        {"object": "embedding", "index": index, "embedding": [round(float(value), 6) for value in vector]}
        for index, vector in enumerate(vectors)
    ]
    return {
        "object": "list",
        "data": data,
        "model": model,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


__all__ = [
    "chunk_payload",
    "embeddings_payload",
    "models_payload",
    "parse_embeddings",
    "to_chat_request",
    "to_openai_response",
    "usage_payload",
]
