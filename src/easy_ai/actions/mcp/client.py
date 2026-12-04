"""MCP 客户端：握手/无状态两条路径、tools/list、tools/call、工具代理。"""
from __future__ import annotations

import itertools
import logging
from typing import Any, Dict, List, Optional

from ...kernel.errors import ProtocolError
from ..base import Tool
from ..types import ToolContext, ToolResult, ToolSpec
from . import codec
from .codec import RpcError
from .transport import Transport

_log = logging.getLogger(__name__)


class McpClient:
    def __init__(
        self,
        transport: Transport,
        *,
        protocol_version: str = codec.PROTOCOL_VERSION,
        client_info: Optional[Dict[str, Any]] = None,
        timeout_s: float = 20.0,
        compat: bool = True,
    ) -> None:
        self.transport = transport
        self.protocol_version = protocol_version
        self.client_info = client_info or {"name": "peasy-ai", "version": "1.x"}
        self.timeout_s = float(timeout_s)
        self.compat = bool(compat)
        self.stateless = False
        self.server_info: Dict[str, Any] = {}
        self.capabilities: Dict[str, Any] = {}
        self._ids = itertools.count(1)
        self._connected = False

    # ------------------------------------------------------------------
    def connect(self) -> Dict[str, Any]:
        self.transport.start()
        self._connected = True
        if self.compat:
            try:
                result = self._request(
                    "initialize",
                    {
                        "protocolVersion": self.protocol_version,
                        "capabilities": {"roots": {"listChanged": False}},
                        "clientInfo": self.client_info,
                    },
                )
                self.server_info = dict((result or {}).get("serverInfo") or {})
                self.capabilities = dict((result or {}).get("capabilities") or {})
                negotiated = (result or {}).get("protocolVersion") or self.protocol_version
                self.protocol_version = str(negotiated)
                self._notify("notifications/initialized", {})
                self.stateless = False
                return result or {}
            except (RpcError, ProtocolError) as exc:
                if isinstance(exc, RpcError) and exc.code not in (
                    codec.METHOD_NOT_FOUND,
                    codec.INVALID_REQUEST,
                    codec.INVALID_PARAMS,
                ):
                    raise
                _log.debug("服务端不支持 initialize，改走无状态路径：%s", exc)
        self.stateless = True
        # 无状态模式下不握手，直接探一次 tools/list 确认可用
        listed = self._request("tools/list", self._stateless_meta())
        self.server_info = {"name": "unknown(stateless)", "version": ""}
        self.capabilities = {"tools": {"listChanged": False}}
        return {"protocolVersion": self.protocol_version, "capabilities": self.capabilities, "tools": listed}

    def close(self) -> None:
        self._connected = False
        self.transport.close()

    def __enter__(self) -> "McpClient":
        self.connect()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    def _stateless_meta(self) -> Optional[Dict[str, Any]]:
        if not self.stateless:
            return None
        return {"_meta": {"io.modelcontextprotocol/clientInfo": self.client_info}}

    def _next_id(self) -> int:
        return next(self._ids)

    def _request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        request_id = self._next_id()
        self.transport.send(codec.request(request_id, method, params))
        deadline = self.timeout_s
        while deadline > 0:
            message = self.transport.recv(timeout_s=deadline)
            if message is None:
                break
            kind = codec.classify(message)
            if kind in ("response", "error") and message.get("id") == request_id:
                if kind == "error":
                    error = message.get("error") or {}
                    raise RpcError(
                        int(error.get("code", codec.INTERNAL_ERROR)),
                        str(error.get("message", "")),
                        error.get("data"),
                    )
                return message.get("result")
            if kind == "request":
                # 服务端反向请求一律拒绝，避免被拖入未实现的采样/根目录流程
                self.transport.send(
                    codec.failure(message.get("id"), codec.METHOD_NOT_FOUND, f"不支持的方法：{message.get('method')}")
                )
        raise ProtocolError(
            f"MCP 请求超时（{method}）",
            details={"method": method, "timeout_s": self.timeout_s, "stderr": self.transport.stderr_tail()},
        )

    def _notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        self.transport.send(codec.notification(method, params))

    # ------------------------------------------------------------------
    def list_tools(self) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        for _ in range(50):
            params: Dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            if self.stateless:
                params.update(self._stateless_meta() or {})
            result = self._request("tools/list", params or None) or {}
            batch = result.get("tools") or []
            if not isinstance(batch, list):
                raise ProtocolError("tools/list 返回的 tools 不是数组")
            tools.extend(item for item in batch if isinstance(item, dict))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None, *, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {"name": str(name), "arguments": dict(arguments or {})}
        if self.stateless:
            params.update(self._stateless_meta() or {})
        previous = self.timeout_s
        if timeout_s:
            self.timeout_s = float(timeout_s)
        try:
            result = self._request("tools/call", params)
        finally:
            self.timeout_s = previous
        return result if isinstance(result, dict) else {"content": [], "isError": False}

    def ping(self) -> bool:
        try:
            self._request("ping", None)
            return True
        except (RpcError, ProtocolError):
            return False

    def describe(self) -> Dict[str, Any]:
        return {
            "protocol": self.protocol_version,
            "stateless": self.stateless,
            "server": self.server_info,
            "capabilities": sorted(self.capabilities),
            "transport": self.transport.name,
            "connected": self._connected,
        }


class McpToolProxy(Tool):
    """把远端 MCP 工具包装成本地 Tool，于是权限/审批/审计对它同样生效。"""

    def __init__(self, client: McpClient, tool: Dict[str, Any], *, server: str = "mcp") -> None:
        annotations = tool.get("annotations") or {}
        if annotations.get("readOnlyHint"):
            risk = "read"
        elif annotations.get("destructiveHint"):
            risk = "write"
        else:
            risk = "net"
        raw_name = str(tool.get("name") or "unnamed")
        self.remote_name = raw_name
        self.client = client
        self.spec = ToolSpec(
            name=f"{server}__{raw_name}" if server and server != "mcp" else raw_name,
            description=str(tool.get("description") or ""),
            parameters=tool.get("inputSchema") or {"type": "object", "properties": {}},
            risk=risk,
            source=f"mcp:{server}",
            idempotent=bool(annotations.get("idempotentHint", False)),
            timeout_s=float(tool.get("timeout_s", 20) or 20),
        )

    def __call__(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        payload = self.client.call_tool(self.remote_name, dict(kwargs))
        body = codec.tool_result_payload(payload)
        text = codec.content_to_text(payload)
        if body["is_error"]:
            return ToolResult(ok=False, error=text or "MCP 工具返回错误", data=body["structured"])
        return ToolResult(ok=True, data=body["structured"] if body["structured"] is not None else text)


__all__ = ["McpClient", "McpToolProxy"]
