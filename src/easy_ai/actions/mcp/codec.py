"""MCP 编解码：JSON-RPC 2.0 消息构造、分类、Content 块归一化。

版本说明（务实处理）：``2026-07-28`` 修订版把 MCP 变成**无状态**协议，
不再强制 ``initialize`` 握手；而现存大量服务端仍是 ``2025-06-18`` / ``2025-03-26``
的有状态实现。因此这里同时提供两条路径：
- ``stateless=True``：直接发 ``tools/list``，不再握手（新规范）；
- ``stateless=False``：先 ``initialize`` 协商版本（兼容旧服务端）。
客户端默认先试无状态、失败再回落握手，见 ``client.McpClient.connect``。
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

JSONRPC_VERSION = "2.0"
PROTOCOL_VERSION = "2026-07-28"
SUPPORTED_VERSIONS = ("2026-07-28", "2025-06-18", "2025-03-26")

# JSON-RPC 标准错误码 + MCP 预留
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

_ERROR_TEXT = {
    PARSE_ERROR: "解析失败",
    INVALID_REQUEST: "请求不合法",
    METHOD_NOT_FOUND: "方法不存在",
    INVALID_PARAMS: "参数不合法",
    INTERNAL_ERROR: "内部错误",
}


class RpcError(Exception):
    """服务端返回的 JSON-RPC 错误。"""

    def __init__(self, code: int, message: str = "", data: Any = None) -> None:
        self.code = int(code)
        self.message = message or _ERROR_TEXT.get(self.code, "RPC 错误")
        self.data = data
        super().__init__(f"[{self.code}] {self.message}")


def request(request_id: Any, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    message: Dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "id": request_id, "method": str(method)}
    if params is not None:
        message["params"] = params
    return message


def notification(method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    message: Dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": str(method)}
    if params is not None:
        message["params"] = params
    return message


def success(request_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def failure(request_id: Any, code: int, message: str = "", data: Any = None) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": int(code), "message": message or _ERROR_TEXT.get(int(code), "错误")}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": error}


def classify(message: Any) -> str:
    if not isinstance(message, dict) or message.get("jsonrpc") != JSONRPC_VERSION:
        return "invalid"
    if "method" in message:
        return "request" if "id" in message else "notification"
    if "error" in message:
        return "error"
    if "result" in message:
        return "response"
    return "invalid"


def parse_line(line: str) -> Dict[str, Any]:
    text = (line or "").strip()
    if not text:
        raise RpcError(PARSE_ERROR, "空行不是合法消息")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RpcError(PARSE_ERROR, f"JSON 解析失败：{exc.msg}") from exc
    kind = classify(data)
    if kind == "invalid":
        raise RpcError(INVALID_REQUEST, "不符合 JSON-RPC 2.0 的消息")
    return data


def dump(message: Dict[str, Any]) -> str:
    return json.dumps(message, ensure_ascii=False, separators=(",", ":"), default=str)


# ----------------------------------------------------------------------
# Content 归一化
# ----------------------------------------------------------------------
def content_to_text(result: Optional[Dict[str, Any]]) -> str:
    """把 MCP ``content`` 数组压成纯文本；未知类型保留类型名占位。"""
    if not isinstance(result, dict):
        return ""
    blocks = result.get("content")
    if not isinstance(blocks, list):
        structured = result.get("structuredContent")
        return json.dumps(structured, ensure_ascii=False, default=str) if structured is not None else ""
    parts: List[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "image":
            parts.append(f"[image {block.get('mimeType', 'unknown')}]")
        elif kind == "audio":
            parts.append(f"[audio {block.get('mimeType', 'unknown')}]")
        elif kind in ("resource", "resource_link"):
            resource = block.get("resource") or block
            uri = resource.get("uri") or block.get("uri") or ""
            parts.append(f"[resource {uri}]")
        else:
            parts.append(f"[{kind or 'unknown'}]")
    return "\n".join(part for part in parts if part)


def tool_result_payload(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    payload = result if isinstance(result, dict) else {}
    return {
        "content": payload.get("content") or [],
        "structured": payload.get("structuredContent"),
        "is_error": bool(payload.get("isError", False)),
    }


__all__ = [
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "INTERNAL_ERROR",
    "JSONRPC_VERSION",
    "METHOD_NOT_FOUND",
    "PARSE_ERROR",
    "PROTOCOL_VERSION",
    "RpcError",
    "SUPPORTED_VERSIONS",
    "classify",
    "content_to_text",
    "dump",
    "failure",
    "notification",
    "parse_line",
    "request",
    "success",
    "tool_result_payload",
]
