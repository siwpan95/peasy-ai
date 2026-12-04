"""工具基类与函数包装：把普通函数变成带 schema 的工具。"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, Mapping, Optional

from ..kernel.errors import ToolError
from .types import ToolContext, ToolResult, ToolSpec

_PY_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    tuple: "array",
    dict: "object",
}


class Tool:
    """最小工具契约：``spec`` + ``__call__``。"""

    spec: ToolSpec

    @property
    def name(self) -> str:
        return self.spec.name

    def __call__(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:  # pragma: no cover
        raise NotImplementedError

    def run(self, ctx: ToolContext, args: Mapping[str, Any] | None = None) -> ToolResult:
        return self(ctx, **dict(args or {}))

    def __repr__(self) -> str:  # pragma: no cover - 直观
        return f"<Tool {self.spec.name} risk={self.spec.risk} source={self.spec.source}>"


def _annotation_name(annotation: Any, default: Any = inspect.Parameter.empty) -> str:
    if annotation in _PY_TO_JSON:
        return _PY_TO_JSON[annotation]
    if annotation is inspect.Parameter.empty:
        if default is not inspect.Parameter.empty and default is not None:
            mapped = _PY_TO_JSON.get(type(default))
            if mapped:
                return mapped
        return "string"
    return "string"


def build_schema(func: Callable[..., Any], *, skip: tuple = ("ctx",)) -> Dict[str, Any]:
    signature = inspect.signature(func)
    properties: Dict[str, Any] = {}
    required = []
    for name, param in signature.parameters.items():
        if name in skip or name.startswith("_"):
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        item: Dict[str, Any] = {"type": _annotation_name(param.annotation, param.default)}
        if param.default is not inspect.Parameter.empty and param.default is not None:
            if isinstance(param.default, (str, int, float, bool)):
                item["default"] = param.default
        properties[name] = item
        if param.default is inspect.Parameter.empty:
            required.append(name)
    schema: Dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    schema["additionalProperties"] = False
    return schema


class FunctionTool(Tool):
    """包装普通函数；参数名即 schema 字段名。"""

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        risk: str = "read",
        source: str = "local",
        parameters: Optional[Dict[str, Any]] = None,
        timeout_s: float = 10.0,
        idempotent: bool = False,
    ) -> None:
        self._func = func
        tool_name = name or getattr(func, "__name__", "tool")
        doc = description if description is not None else (inspect.getdoc(func) or "").strip()
        self.spec = ToolSpec(
            name=tool_name,
            description=doc.splitlines()[0] if doc else "",
            parameters=parameters if parameters is not None else build_schema(func),
            risk=risk,
            timeout_s=timeout_s,
            idempotent=idempotent,
            source=source,
        )

    def __call__(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        try:
            value = self._func(ctx, **kwargs)
        except Exception as exc:  # 工具内部异常统一转成失败结果，不炸掉调用方
            raise ToolError(f"{self.spec.name} 执行失败：{exc}", details={"tool": self.spec.name}) from exc
        if isinstance(value, ToolResult):
            return value
        return ToolResult(ok=True, data=value)


def tool(
    _func: Optional[Callable[..., Any]] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    risk: str = "read",
    source: str = "local",
    parameters: Optional[Dict[str, Any]] = None,
    timeout_s: float = 10.0,
    idempotent: bool = False,
):
    """装饰器：``@tool(risk="read")`` 或 ``@tool``。"""

    def wrap(func: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(
            func,
            name=name,
            description=description,
            risk=risk,
            source=source,
            parameters=parameters,
            timeout_s=timeout_s,
            idempotent=idempotent,
        )

    if _func is not None:
        return wrap(_func)
    return wrap


__all__ = ["FunctionTool", "Tool", "build_schema", "tool"]
