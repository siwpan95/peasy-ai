"""行动层数据契约：工具描述、调用结果、运行上下文。

设计约束：
- 零第三方依赖，``ToolSpec`` 可直接转成 OpenAI function calling 与 MCP 的
  ``inputSchema``，避免同一份描述写三遍；
- 风险等级是字符串枚举而非布尔开关，权限判定按 ``RISK_ORDER`` 单调比较；
- ``ToolContext`` 只携带「运行期事实」，不塞全局状态，便于并发与测试。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# 风险从低到高；权限判定用序号比较，新增级别必须追加在末尾，不能插队。
RISK_LEVELS = ("read", "write", "exec", "net", "pay")
RISK_ORDER: Dict[str, int] = {name: index for index, name in enumerate(RISK_LEVELS)}


def risk_rank(risk: str) -> int:
    """未知风险按最高级处理：拼错 ``risk`` 不会意外获得低权限。"""
    return RISK_ORDER.get(str(risk), len(RISK_LEVELS))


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

    def as_openai_function(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters or {"type": "object", "properties": {}},
            },
        }

    def as_mcp_tool(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.parameters or {"type": "object", "properties": {}},
            "annotations": {
                "readOnlyHint": self.risk == "read",
                "idempotentHint": bool(self.idempotent),
                "destructiveHint": self.risk in ("write", "exec"),
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "risk": self.risk,
            "scopes": list(self.scopes),
            "idempotent": self.idempotent,
            "timeout_s": self.timeout_s,
            "source": self.source,
        }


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

    def to_text(self) -> str:
        if not self.ok:
            return self.error or "工具执行失败"
        if isinstance(self.data, str):
            return self.data
        try:
            return json.dumps(self.data, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(self.data)


@dataclass
class ToolContext:
    run_id: str = ""
    workspace: str = "."
    dry_run: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    # 由 executor 注入；工具内不应重复构造沙箱
    sandbox: Optional[Any] = None

    def note(self, key: str, value: Any) -> None:
        self.metadata[key] = value


__all__ = [
    "RISK_LEVELS",
    "RISK_ORDER",
    "ToolContext",
    "ToolResult",
    "ToolSpec",
    "risk_rank",
]
