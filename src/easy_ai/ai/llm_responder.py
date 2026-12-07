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
    examples: Sequence[Any] = ()
    max_tokens: int = 512
    enabled: bool = True

    def respond(self, message: str, *, history: Optional[Sequence[Any]] = None,
                memory_block: str = "", examples: Optional[Sequence[Any]] = None) -> str:
        if not self.enabled:
            raise LLMUnavailable("features.llm 未启用")
        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message(role="system", content=self.system_prompt))
        if memory_block.strip():
            # P1-3：召回记忆注入 system 之后、历史之前——既不污染系统指令，
            # 又让模型在生成前看到；trace 侧由调用方记录 memory_hits。
            messages.append(Message(role="system", content=memory_block.strip()))
        # P0-3：上下文学习（ICL）。示例是「任务格式示范」，放在记忆之后、历史之前，
        # 离本轮 query 最近；示例数是调用方的决定（默认 0，行为与接线前一致）。
        for item in (self.examples if examples is None else examples):
            pair = _as_pair(item)
            if pair:
                messages.append(Message(role="user", content=pair[0]))
                messages.append(Message(role="assistant", content=pair[1]))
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


def _as_pair(item: Any) -> Optional[tuple]:
    """把一条示例归一成 (user, assistant)；格式不对返回 None（不抛，不塞半条）。"""
    if isinstance(item, dict):
        user = item.get("user") or item.get("input") or item.get("q")
        bot = item.get("assistant") or item.get("output") or item.get("a")
    elif isinstance(item, (tuple, list)) and len(item) >= 2:
        user, bot = item[0], item[1]
    else:
        return None
    if isinstance(user, str) and isinstance(bot, str) and user.strip() and bot.strip():
        return (user.strip(), bot.strip())
    return None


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


def _env_flag(name: str) -> Optional[bool]:
    """读 `PEASY__FEATURES__<NAME>` 覆盖（main.py 的 --features.* 落到这里）。"""
    import os
    raw = os.environ.get(f"PEASY__FEATURES__{name.upper()}")
    if raw is None:
        return None
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def build_responder(config: Any, *, router: Any = None) -> Optional[LLMBackedResponder]:
    """按 features 开关构造 responder；未启用返回 None（零行为变化）。

    开关名兼容（2026-12-06 复核 1）：报告 P0-3 与阶段 1 验收命令写的是
    `features.llm_primary=true`，而 `kernel/config.py` 的 DEFAULTS 只有 `features.llm`。
    两者都必须能打开通道——否则「按报告原文敲命令不生效」。

    覆盖优先级：环境变量（命令行 --features.*）> 配置文件 > 默认 false。
    AICore 用的是 ai 包自己的 ConfigLoader，不经过 kernel.Config，
    所以这里必须显式查环境变量，否则 serve 能开而 AICore 打不开。
    """
    features = _cfg_get(config, "features", {}) or {}
    if not isinstance(features, dict):
        features = {}
    enabled = (
        _env_flag("llm_primary") is True
        or _env_flag("llm") is True
        or bool(features.get("llm_primary", False))
        or bool(features.get("llm", False))
    )
    if not enabled:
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
        examples=tuple(llm_cfg.get("examples") or ()),
        max_tokens=int(llm_cfg.get("max_tokens", 512) or 512),
        enabled=True,
    )


__all__ = ["LLMBackedResponder", "LLMUnavailable", "build_responder"]
