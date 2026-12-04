"""MCP（Model Context Protocol）：编解码、传输、客户端、服务端。

版本策略：默认按 ``2026-07-28`` 的无状态形态通信，同时保留 ``initialize``
握手分支以兼容 ``2025-06-18`` / ``2025-03-26`` 的服务端。
"""
from __future__ import annotations

from .client import McpClient, McpToolProxy
from .codec import PROTOCOL_VERSION, SUPPORTED_VERSIONS, RpcError
from .server import McpServer
from .transport import InMemoryTransport, StdioStreamTransport, StdioTransport, Transport

__all__ = [
    "InMemoryTransport",
    "McpClient",
    "McpServer",
    "McpToolProxy",
    "PROTOCOL_VERSION",
    "RpcError",
    "SUPPORTED_VERSIONS",
    "StdioStreamTransport",
    "StdioTransport",
    "Transport",
]
