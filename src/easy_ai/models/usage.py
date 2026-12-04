"""token 估算、成本计量与用量汇总（不依赖 tokenizer）。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List

from .types import Message, Usage

_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
_WORD = re.compile(r"[A-Za-z0-9_]+")


def estimate_tokens(text: str) -> int:
    """粗估 token：CJK 每字 1 个，拉丁按词/4 字符取较大者。"""
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    latin_chars = sum(1 for ch in text if ch.isascii() and not ch.isspace())
    words = len(_WORD.findall(text))
    return max(cjk + max(1, latin_chars // 4), words, 1)


def estimate_messages_tokens(messages: Iterable[Message], per_message: int = 4) -> int:
    total = 0
    for message in messages:
        total += per_message + estimate_tokens(message.content)
        for call in message.tool_calls:
            total += estimate_tokens(str(call))
    return total


def cost_of(usage: Usage, config: Dict[str, Any] | None = None) -> float:
    """按每千 token 单价计算成本；未配置单价按 0。"""
    config = config or {}
    input_price = float(config.get("cost_per_1k_input", 0.0) or 0.0)
    output_price = float(config.get("cost_per_1k_output", 0.0) or 0.0)
    return (
        usage.prompt_tokens / 1000.0 * input_price
        + usage.completion_tokens / 1000.0 * output_price
    )


@dataclass
class UsageMeter:
    """按会话/进程累计 token 与成本。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    calls: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)

    def record(self, usage: Usage, *, provider: str = "", model: str = "") -> Usage:
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.cost += usage.cost
        self.calls += 1
        self.history.append(
            {
                "provider": provider,
                "model": model,
                "usage": usage.to_dict(),
            }
        )
        return usage

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost": round(self.cost, 6),
        }

    def reset(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost = 0.0
        self.calls = 0
        self.history.clear()
