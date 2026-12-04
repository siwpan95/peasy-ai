"""内置工具：时间、数学、骰子、只读文件、HTTP GET（白名单）。

一律零依赖、纯标准库，且都**不接受**来自模型的代码/命令字符串：
- 数学用 AST 白名单求值，不用 ``eval``；
- HTTP 只允许 GET/HEAD，域名必须白名单，私网地址拦截；
- 读文件只能落在沙箱 root 内。
"""
from __future__ import annotations

import ast
import http.client
import math
import operator
import secrets
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from ..kernel.errors import PolicyDenied, ToolError
from .base import Tool
from .netguard import check_redirect, check_url
from .types import ToolContext, ToolResult, ToolSpec

# ----------------------------------------------------------------------
# 时间
# ----------------------------------------------------------------------
class TimeNowTool(Tool):
    spec = ToolSpec(
        name="time_now",
        description="返回当前时间（本地 ISO、UTC ISO、Unix 秒）",
        parameters={
            "type": "object",
            "properties": {"tz": {"type": "string", "description": "仅接受 local 或 utc"}},
            "additionalProperties": False,
        },
        risk="read",
        idempotent=True,
    )

    def __call__(self, ctx: ToolContext, tz: str = "local") -> ToolResult:
        zone = str(tz or "local").lower()
        if zone not in ("local", "utc"):
            raise PolicyDenied("tz 只接受 local 或 utc")
        utc_now = datetime.now(timezone.utc)
        now = datetime.now().astimezone() if zone == "local" else utc_now
        return ToolResult(
            ok=True,
            data={
                "iso": now.isoformat(),
                "utc": utc_now.isoformat().replace("+00:00", "Z"),
                "epoch": int(time.time()),
                "tz": zone,
            },
        )


# ----------------------------------------------------------------------
# 数学
# ----------------------------------------------------------------------
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "fabs": math.fabs,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "degrees": math.degrees,
    "radians": math.radians,
    "hypot": math.hypot,
    "gcd": math.gcd,
    "factorial": math.factorial,
}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf}
_MAX_NODES = 64
_MAX_DEPTH = 12
_MAX_EXPONENT = 64


def safe_eval(expression: str) -> float:
    """只接受数字、四则运算与白名单函数；其它一律拒绝。"""
    text = str(expression or "").strip()
    if not text:
        raise PolicyDenied("表达式为空")
    if len(text) > 512:
        raise PolicyDenied("表达式过长（上限 512 字符）")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise PolicyDenied(f"表达式语法错误：{exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
        raise PolicyDenied("表达式过于复杂（节点数超限）")

    def ev(node: ast.AST, depth: int = 0) -> Any:
        if depth > _MAX_DEPTH:
            raise PolicyDenied("表达式嵌套过深")
        if isinstance(node, ast.Expression):
            return ev(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise PolicyDenied(f"不支持的常量：{node.value!r}")
            return node.value
        if isinstance(node, ast.Name):
            if node.id in _CONSTS:
                return _CONSTS[node.id]
            raise PolicyDenied(f"未知名字：{node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left = ev(node.left, depth + 1)
            right = ev(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(float(right)) > _MAX_EXPONENT:
                raise PolicyDenied(f"指数过大（上限 {_MAX_EXPONENT}）")
            try:
                value = _BINOPS[type(node.op)](left, right)
            except ZeroDivisionError as exc:
                raise PolicyDenied("除以零") from exc
            except OverflowError as exc:
                raise PolicyDenied("数值溢出") from exc
            if isinstance(value, complex):
                raise PolicyDenied("结果不是实数")
            return value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand, depth + 1))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                raise PolicyDenied("函数不在白名单内")
            if node.keywords:
                raise PolicyDenied("不接受关键字参数")
            args = [ev(arg, depth + 1) for arg in node.args]
            try:
                return _FUNCS[node.func.id](*args)
            except (TypeError, ValueError, OverflowError) as exc:
                raise PolicyDenied(f"函数调用失败：{exc}") from exc
        raise PolicyDenied(f"不支持的语法：{type(node).__name__}")

    result = ev(tree)
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise PolicyDenied("结果不是数字")
    return result


class MathTool(Tool):
    spec = ToolSpec(
        name="math_eval",
        description="计算数学表达式（四则运算与白名单函数）",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "minLength": 1, "maxLength": 512},
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        risk="read",
        idempotent=True,
    )

    def __call__(self, ctx: ToolContext, expression: str) -> ToolResult:
        return ToolResult(ok=True, data={"expression": expression, "value": safe_eval(expression)})


# ----------------------------------------------------------------------
# 骰子
# ----------------------------------------------------------------------
class DiceTool(Tool):
    spec = ToolSpec(
        name="dice_roll",
        description="掷骰子：n 个 s 面骰，可选种子便于复现",
        parameters={
            "type": "object",
            "properties": {
                "n": {"type": "integer", "minimum": 1, "maximum": 100, "default": 1},
                "sides": {"type": "integer", "minimum": 2, "maximum": 1000, "default": 6},
                "seed": {"type": "integer"},
            },
            "additionalProperties": False,
        },
        risk="read",
        idempotent=False,
    )

    def __call__(self, ctx: ToolContext, n: int = 1, sides: int = 6, seed: Optional[int] = None) -> ToolResult:
        count = int(n)
        faces = int(sides)
        if not 1 <= count <= 100:
            raise PolicyDenied("n 必须在 1..100")
        if not 2 <= faces <= 1000:
            raise PolicyDenied("sides 必须在 2..1000")
        if seed is None:
            rng = secrets.SystemRandom()
        else:
            import random

            rng = random.Random(int(seed))
        rolls: List[int] = [rng.randint(1, faces) for _ in range(count)]
        return ToolResult(
            ok=True,
            data={"rolls": rolls, "total": sum(rolls), "n": count, "sides": faces},
        )


# ----------------------------------------------------------------------
# 只读文件
# ----------------------------------------------------------------------
class ReadFileTool(Tool):
    spec = ToolSpec(
        name="read_file",
        description="读取沙箱工作区内的文本文件（有大小上限）",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "encoding": {"type": "string", "enum": ["utf-8", "gbk"]},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        risk="read",
        idempotent=True,
    )

    def __call__(self, ctx: ToolContext, path: str, encoding: str = "utf-8") -> ToolResult:
        sandbox = getattr(ctx, "sandbox", None)
        if sandbox is None:
            raise PolicyDenied("未配置沙箱，拒绝读取")
        text = sandbox.read_text(path, encoding=encoding)
        resolved = sandbox.resolve(path)
        return ToolResult(
            ok=True,
            data={"path": str(resolved), "chars": len(text), "text": text},
            artifacts=[str(resolved)],
        )


# ----------------------------------------------------------------------
# HTTP GET
# ----------------------------------------------------------------------
class _GuardedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(
        self,
        allow_hosts: Sequence[str],
        allow_private: bool,
        resolve: bool = True,
        allow_ports: Optional[Sequence[int]] = None,
    ) -> None:
        self.allow_hosts = list(allow_hosts)
        self.allow_private = allow_private
        self.resolve = resolve
        self.allow_ports = tuple(allow_ports or (80, 443))

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102 - 标准签名
        check_redirect(
            req.full_url,
            newurl,
            self.allow_hosts,
            allow_private=self.allow_private,
            allow_ports=self.allow_ports,
            resolve=self.resolve,
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class HttpGetTool(Tool):
    spec = ToolSpec(
        name="http_get",
        description="对白名单域名发起 HTTP GET（禁止私网地址与重定向跳白名单）",
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "minLength": 1, "maxLength": 2048},
                "max_bytes": {"type": "integer", "minimum": 1, "maximum": 1048576, "default": 65536},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        risk="net",
        timeout_s=15.0,
    )

    def __init__(
        self,
        allow_hosts: Optional[Sequence[str]] = None,
        *,
        allow_private: bool = False,
        timeout_s: float = 10.0,
        max_bytes: int = 65536,
        resolve: bool = True,
        allow_ports: Optional[Sequence[int]] = None,
    ) -> None:
        self.allow_hosts = list(allow_hosts or [])
        self.allow_private = bool(allow_private)
        self.allow_ports = tuple(allow_ports or (80, 443))
        self.timeout_s = float(timeout_s)
        self.max_bytes = int(max_bytes)
        self.resolve = bool(resolve)

    def __call__(self, ctx: ToolContext, url: str, max_bytes: int = 0) -> ToolResult:
        safe_url = check_url(
            url,
            self.allow_hosts,
            allow_private=self.allow_private,
            allow_ports=self.allow_ports,
            resolve=self.resolve,
        )
        limit = min(int(max_bytes) if max_bytes else self.max_bytes, self.max_bytes)
        opener = urllib.request.build_opener(
            _GuardedRedirect(self.allow_hosts, self.allow_private, self.resolve, self.allow_ports)
        )
        request = urllib.request.Request(
            safe_url,
            method="GET",
            headers={"User-Agent": "peasy-ai/1.x (+https://pypi.org/project/peasy-ai/)", "Accept": "*/*"},
        )
        try:
            with opener.open(request, timeout=self.timeout_s) as response:
                raw = response.read(limit + 1)
                status = getattr(response, "status", None) or response.getcode()
                content_type = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            return ToolResult(
                ok=False,
                error=f"HTTP {exc.code}",
                data={"status": exc.code, "url": safe_url},
            )
        except urllib.error.URLError as exc:
            return ToolResult(ok=False, error=f"请求失败：{exc.reason}", data={"url": safe_url})
        except (TimeoutError, http.client.HTTPException) as exc:
            return ToolResult(ok=False, error=f"请求超时或中断：{exc}", data={"url": safe_url})

        truncated = len(raw) > limit
        body = raw[:limit]
        charset = "utf-8"
        for chunk in content_type.split(";"):
            if chunk.strip().lower().startswith("charset="):
                charset = chunk.split("=", 1)[1].strip() or "utf-8"
        try:
            text = body.decode(charset, errors="replace")
        except LookupError:
            text = body.decode("utf-8", errors="replace")
        return ToolResult(
            ok=True,
            data={
                "url": safe_url,
                "status": status,
                "content_type": content_type,
                "bytes": len(body),
                "truncated": truncated,
                "text": text,
            },
            metrics={"truncated": truncated},
        )


def build_builtin_tools(
    allow_hosts: Optional[Sequence[str]] = None,
    *,
    allow_private: bool = False,
    timeout_s: float = 10.0,
    max_file_bytes: int = 1_048_576,
    allow_ports: Optional[Sequence[int]] = None,
) -> List[Tool]:
    return [
        TimeNowTool(),
        MathTool(),
        DiceTool(),
        ReadFileTool(),
        HttpGetTool(
            allow_hosts,
            allow_private=allow_private,
            timeout_s=timeout_s,
            allow_ports=allow_ports,
        ),
    ]


__all__ = [
    "DiceTool",
    "HttpGetTool",
    "MathTool",
    "ReadFileTool",
    "TimeNowTool",
    "build_builtin_tools",
    "safe_eval",
]
