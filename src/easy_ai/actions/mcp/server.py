"""MCP 服务端：把本地工具注册表通过 JSON-RPC 暴露出去。

安全默认：``tools/call`` 走同一个 ``ToolExecutor``，因此权限、审批、审计、超时
对 MCP 调用同样生效 —— 不是「开了个后门直接调函数」。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ...kernel.errors import PeasyError, ProtocolError
from ...kernel.version import VERSION
from ..registry import ToolRegistry
from ..types import ToolContext
from . import codec
from .transport import Transport

_log = logging.getLogger(__name__)


class McpServer:
    def __init__(
        self,
        registry: ToolRegistry,
        *,
        name: str = "peasy-ai",
        version: str = VERSION,
        executor: Any = None,
        expose_max_risk: Optional[str] = None,
    ) -> None:
        self.registry = registry
        self.name = name
        self.version = version
        self.executor = executor
        self.expose_max_risk = expose_max_risk

    # ------------------------------------------------------------------
    def _tools(self) -> List[Dict[str, Any]]:
        return self.registry.mcp_tools(max_risk=self.expose_max_risk)

    def handle(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        kind = codec.classify(message)
        if kind == "notification":
            return None
        if kind != "request":
            return codec.failure(message.get("id"), codec.INVALID_REQUEST, "只接受请求或通知")

        request_id = message.get("id")
        method = str(message.get("method") or "")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return codec.failure(request_id, codec.INVALID_PARAMS, "params 必须是对象")

        try:
            if method == "initialize":
                return codec.success(request_id, self._initialize(params))
            if method == "ping":
                return codec.success(request_id, {})
            if method == "tools/list":
                return codec.success(request_id, {"tools": self._tools()})
            if method == "tools/call":
                return codec.success(request_id, self._call(params))
            if method in ("resources/list",):
                return codec.success(request_id, {"resources": []})
            if method in ("prompts/list",):
                return codec.success(request_id, {"prompts": []})
            if method in ("logging/setLevel", "notifications/initialized"):
                return codec.success(request_id, {})
            return codec.failure(request_id, codec.METHOD_NOT_FOUND, f"不支持的方法：{method}")
        except ProtocolError as exc:
            return codec.failure(request_id, codec.INTERNAL_ERROR, exc.message, exc.details)
        except Exception as exc:  # 服务端不能因为单个请求崩掉
            _log.exception("MCP 请求处理失败：%s", method)
            return codec.failure(request_id, codec.INTERNAL_ERROR, str(exc))

    # ------------------------------------------------------------------
    def _initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        requested = str(params.get("protocolVersion") or codec.PROTOCOL_VERSION)
        negotiated = requested if requested in codec.SUPPORTED_VERSIONS else codec.PROTOCOL_VERSION
        return {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"listChanged": False, "subscribe": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": {"name": self.name, "version": self.version},
            "instructions": "peasy-ai MCP 服务端：tools/call 受权限与审批约束。",
        }

    def _call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        if not name:
            raise ProtocolError("tools/call 缺少 name")
        if not isinstance(arguments, dict):
            raise ProtocolError("arguments 必须是对象")
        if self.executor is None:
            raise ProtocolError("服务端未配置执行器，拒绝调用")
        try:
            result = self.executor.call(name, arguments, ctx=ToolContext(dry_run=bool(params.get("_dry_run"))))
        except PeasyError as exc:
            # 策略类错误按工具执行错误返回，客户端能原样展示 code
            return {
                "content": [{"type": "text", "text": f"[{exc.code}] {exc.message}"}],
                "isError": True,
            }
        payload: Dict[str, Any] = {
            "content": [{"type": "text", "text": result.to_text()}],
            "isError": not result.ok,
        }
        if isinstance(result.data, (dict, list)):
            payload["structuredContent"] = result.data
        return payload

    # ------------------------------------------------------------------
    def serve(self, transport: Transport, *, max_messages: int = 0) -> int:
        """在给定传输上跑消息循环；``max_messages=0`` 表示不设上限。"""
        transport.start()
        handled = 0
        try:
            while max_messages <= 0 or handled < max_messages:
                message = transport.recv(timeout_s=30.0)
                if message is None:
                    break
                response = self.handle(message)
                if response is not None:
                    transport.send(response)
                handled += 1
        finally:
            transport.close()
        return handled

    def serve_stdio(self, stdin: Any = None, stdout: Any = None) -> int:
        """在当前进程的 stdin/stdout 上服务（``peasy mcp serve`` 走这条）。"""
        from .transport import StdioStreamTransport

        return self.serve(StdioStreamTransport(stdin, stdout))


__all__ = ["McpServer"]
