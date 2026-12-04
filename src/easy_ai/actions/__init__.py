"""行动层：工具、权限、沙箱、审批、技能、MCP、A2A。

P0 只提供工具协议与默认拒绝实现；真实工具与 MCP 在 P4 落地。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)
    risk: str = "read"  # read / write / exec / net / pay
    scopes: tuple = ()
    idempotent: bool = False
    timeout_s: float = 10.0
    dry_run: bool = False
    source: str = "local"


@dataclass
class ToolResult:
    ok: bool = False
    data: Any = None
    error: str = ""
    artifacts: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "data": self.data,
            "error": self.error,
            "artifacts": list(self.artifacts),
            "metrics": dict(self.metrics),
        }


@dataclass
class ToolContext:
    run_id: str = ""
    workspace: str = "."
    dry_run: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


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

    def __call__(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        return ToolResult(ok=False, error="工具能力未启用；在 features.tools 设为 true 后重试")


__all__ = ["DenyTool", "ToolContext", "ToolResult", "ToolSpec"]
