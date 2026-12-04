"""工具注册表：名字唯一、按风险/来源筛选、导出 OpenAI 与 MCP 描述。"""
from __future__ import annotations

from fnmatch import fnmatch
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..kernel.errors import ContractError
from .base import Tool
from .types import ToolSpec, risk_rank


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    # ------------------------------------------------------------------
    def register(self, tool: Tool, *, replace: bool = False) -> None:
        spec = getattr(tool, "spec", None)
        if not isinstance(spec, ToolSpec):
            raise ContractError("注册对象缺少 ToolSpec")
        if not spec.name:
            raise ContractError("工具必须有名字")
        if spec.name in self._tools and not replace:
            raise ContractError(f"工具重复注册：{spec.name}")
        self._tools[spec.name] = tool

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def require(self, name: str) -> Tool:
        found = self._tools.get(name)
        if found is None:
            raise ContractError(
                f"未知工具：{name}", details={"known": sorted(self._tools)}
            )
        return found

    # ------------------------------------------------------------------
    def names(self) -> List[str]:
        return sorted(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def all(self) -> List[Tool]:
        return [self._tools[name] for name in self.names()]

    def select(
        self,
        *,
        allow: Optional[Sequence[str]] = None,
        deny: Optional[Sequence[str]] = None,
        max_risk: Optional[str] = None,
        source: Optional[str] = None,
    ) -> List[Tool]:
        """allow 为空表示不额外限制；deny 优先于 allow。"""
        limit = risk_rank(max_risk) if max_risk else None
        chosen: List[Tool] = []
        for item in self.all():
            name = item.spec.name
            if allow and not any(fnmatch(name, pattern) for pattern in allow):
                continue
            if deny and any(fnmatch(name, pattern) for pattern in deny):
                continue
            if limit is not None and risk_rank(item.spec.risk) > limit:
                continue
            if source and item.spec.source != source:
                continue
            chosen.append(item)
        return chosen

    def specs(self, **kwargs: Any) -> List[ToolSpec]:
        return [item.spec for item in self.select(**kwargs)]

    def openai_functions(self, **kwargs: Any) -> List[Dict[str, Any]]:
        return [item.spec.as_openai_function() for item in self.select(**kwargs)]

    def mcp_tools(self, **kwargs: Any) -> List[Dict[str, Any]]:
        return [item.spec.as_mcp_tool() for item in self.select(**kwargs)]

    def describe(self, **kwargs: Any) -> List[Dict[str, Any]]:
        rows = []
        for item in self.select(**kwargs):
            rows.append(
                {
                    "name": item.spec.name,
                    "risk": item.spec.risk,
                    "source": item.spec.source,
                    "description": item.spec.description,
                    "params": sorted((item.spec.parameters or {}).get("properties", {})),
                }
            )
        return rows

    def update(self, tools: Iterable[Tool]) -> None:
        for item in tools:
            self.register(item, replace=True)


__all__ = ["ToolRegistry"]
