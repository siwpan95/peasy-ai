"""行动层：工具、权限、沙箱、审批、内置工具、MCP。

默认全部关闭（``features.tools=false`` / ``features.mcp=false``）：
未启用时 ``DenyTool`` 是唯一的「工具」，任何调用都明确失败。
"""
from __future__ import annotations

from .approval import ApprovalManager, args_digest
from .base import FunctionTool, Tool, build_schema, tool
from .builtin import (
    DiceTool,
    HttpGetTool,
    MathTool,
    ReadFileTool,
    TimeNowTool,
    build_builtin_tools,
    safe_eval,
)
from .executor import ToolExecutor, build_registry
from .permissions import PermissionDecision, PermissionEngine
from .registry import ToolRegistry
from .sandbox import PathSandbox, SubprocessSandbox, scrub_env
from .types import RISK_LEVELS, ToolContext, ToolResult, ToolSpec, risk_rank
from .validate import validate_args


class DenyTool:
    """未启用工具时的占位：任何调用都明确失败。"""

    name = "deny"
    spec = ToolSpec(
        name="deny",
        description="工具能力未启用",
        parameters={"type": "object", "properties": {}},
        risk="read",
    )

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def __call__(self, ctx: ToolContext, **kwargs) -> ToolResult:
        return ToolResult(ok=False, error="工具能力未启用；在 features.tools 设为 true 后重试")


__all__ = [
    "ApprovalManager",
    "DenyTool",
    "DiceTool",
    "FunctionTool",
    "HttpGetTool",
    "MathTool",
    "PathSandbox",
    "PermissionDecision",
    "PermissionEngine",
    "RISK_LEVELS",
    "ReadFileTool",
    "SubprocessSandbox",
    "TimeNowTool",
    "Tool",
    "ToolContext",
    "ToolExecutor",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "args_digest",
    "build_builtin_tools",
    "build_registry",
    "build_schema",
    "risk_rank",
    "safe_eval",
    "scrub_env",
    "tool",
    "validate_args",
]
