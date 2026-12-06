"""LLM-backed responder：把 ModelRouter 接进 AICore 主链路（阶段 1，2026-12-06）。

纪律（承接《AI能力缺口评估与改造路线》P0-3 / 阶段 1）：
- **默认关闭**：只有 `features.llm=true`（或构造时显式 enabled）才走 LLM；
- **降级诚实**：provider 失败/熔断/预算耗尽 → 抛 ``LLMUnavailable``，由 AICore 回落规则链并标 `degraded=true`；
- **不烤盘符**：provider 由 config.models.providers 指定，本机 hf_local 4B 只是默认配置示例；
- **可注入**：router 可外部传入，便于用 mock 做契约测试（不依赖 4B 权重）。

当前只接 `respond`（ChatRequest.messages ← 用户文本 + 可选 system + 历史），
tools 透传留给阶段 2 的 ModelPlanner；本模块不重复实现工具协议。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from ..kernel.errors import ProviderError
from ..models.types import ChatRequest, ChatResponse, Message


class LLMUnavailable(RuntimeError):
    """LLM 通道不可用——AICore 收到后回落规则链并标注 degraded。"""


@dataclass
class LLMBackedResponder:
    router: Any
    system_prompt: str = ""
    max_tokens: int = 512
    enabled: bool = True

    def respond(self, message: str, *, history: Optional[Sequence[Any]] = None,
                memory_block: str = "") -> str:
        if not self.enabled:
            raise LLMUnavailable("features.llm 未启用")
        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message(role="system", content=self.system_prompt))
        if memory_block.strip():
            # P1-3：召回记忆注入 system 之后、历史之前——既不污染系统指令，
            # 又让模型在生成前看到；trace 侧由调用方记录 memory_hits。
            messages.append(Message(role="system", content=memory_block.strip()))
        for item in (history or []):
            # 兼容 Session Turn（user_input/bot_reply）与通用 Message（role/content）
            user = getattr(item, "user_input", None)
            bot = getattr(item, "bot_reply", None)
            if user is not None:
                if isinstance(user, str) and user.strip():
                    messages.append(Message(role="user", content=user))
                if isinstance(bot, str) and bot.strip():
                    messages.append(Message(role="assistant", content=bot))
                continue
            role = getattr(item, "role", None)
            content = getattr(item, "content", None)
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append(Message(role=role, content=content))
        messages.append(Message(role="user", content=message))
        req = ChatRequest(messages=messages, max_tokens=self.max_tokens)
        try:
            response: ChatResponse = self.router.chat(req)
        except (ProviderError, RuntimeError, OSError, ValueError) as exc:
            raise LLMUnavailable(f"LLM 调用失败，回落规则链：{exc}") from exc
        text = (response.message.content or "").strip()
        if not text:
            raise LLMUnavailable("LLM 返回空内容，回落规则链")
        return text


def _cfg_get(config: Any, path: str, default: Any = None) -> Any:
    """兼容 ConfigLoader（.data dict）与 kernel.Config（.get 方法）。"""
    if hasattr(config, "get"):
        return config.get(path, default)
    data = getattr(config, "data", None)
    if isinstance(data, dict):
        node: Any = data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node
    return default


def build_responder(config: Any, *, router: Any = None) -> Optional[LLMBackedResponder]:
    """按 features.llm 构造 responder；未启用返回 None（零行为变化）。"""
    features = _cfg_get(config, "features", {}) or {}
    if not isinstance(features, dict) or not bool(features.get("llm", False)):
        return None
    if router is None:
        from ..models.router import ModelRouter
        from ..kernel.config import Config
        # ModelRouter 要 kernel.Config；取 ConfigLoader 的 raw dict 重建
        data = getattr(config, "data", None)
        router = ModelRouter(Config(data) if isinstance(data, dict) else config)
    llm_cfg = _cfg_get(config, "models.llm_responder", {}) or {}
    return LLMBackedResponder(
        router=router,
        system_prompt=str(llm_cfg.get("system_prompt", "") or ""),
        max_tokens=int(llm_cfg.get("max_tokens", 512) or 512),
        enabled=True,
    )


__all__ = ["LLMBackedResponder", "LLMUnavailable", "build_responder"]
