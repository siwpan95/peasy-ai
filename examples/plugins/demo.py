"""官方插件示例包：provider / tool / guard / pack 各一个。

四种扩展点的区别：
- provider：模型后端，`register(ctx)` 里注册到 `models.providers`；
- tool：工具，注册到 `tools` 注册表；
- guard：护栏，实现 `check(payload) -> GuardDecision`；
- pack：领域包，提供 `MANIFEST` 与 `setup(loader)`。

真实第三方项目应在 `pyproject.toml` 里声明：
```toml
[project.entry-points."easy_ai.plugins"]
demo = "demo_plugins:PLUGIN"
```
"""
from __future__ import annotations

from typing import Any, Dict


class DemoProvider:
    """最小 provider：回显最后一条用户消息，用于链路联调。"""

    name = "demo-echo"

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    def available(self) -> bool:
        return True

    def capabilities(self):
        from easy_ai.models.base import ModelCaps

        return ModelCaps(context_window=2048, tools=False, streaming=False, json_schema=False)

    def chat(self, req):  # noqa: ANN001 - 与 provider 协议一致
        from easy_ai.models.types import ChatResponse, Message, Usage

        last = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
        return ChatResponse(message=Message(role="assistant", content=f"echo: {last}"), usage=Usage(1, 1))


class DemoGuard:
    """最小护栏：拦长度 > 20 的输入。"""

    name = "demo-length"

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        self.limit = int((config or {}).get("limit", 20))

    def check(self, payload: Any):
        from easy_ai.guardrails import GuardDecision

        text = payload if isinstance(payload, str) else str((payload or {}).get("text", ""))
        if len(text) > self.limit:
            return GuardDecision(action="deny", reason=f"demo 插件：超过 {self.limit} 字")
        return GuardDecision(action="allow")


def demo_tool(text: str = "") -> str:
    """工具示例：原样返回并标注来源。"""
    from easy_ai.actions.types import ToolResult

    return ToolResult(ok=True, data={"echo": text, "plugin": "demo"}).to_text()


class Plugin:
    """插件入口：按宿主能力注册。"""

    name = "demo"
    version = "1.0.0"
    kind = "other"

    def __init__(self) -> None:
        self.registered: list[str] = []

    def register(self, context: Any = None) -> None:
        if context is None:
            return
        try:
            context.register("providers", "demo-echo", DemoProvider)
            self.registered.append("providers:demo-echo")
        except Exception:
            pass
        try:
            context.register("guards", "demo-length", DemoGuard)
            self.registered.append("guards:demo-length")
        except Exception:
            pass


PLUGIN = Plugin()

__all__ = ["DemoGuard", "DemoProvider", "PLUGIN", "Plugin", "demo_tool"]
