"""模型提供方基类与 Null 实现。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Sequence

from ..kernel.errors import ProviderError


@dataclass(frozen=True)
class ModelCaps:
    context_window: int = 0
    tools: bool = False
    streaming: bool = False
    json_schema: bool = False
    embeddings: bool = False
    rerank: bool = False
    # system prompt 是否真的影响输出（2026-12-07）。
    # local_tiny 这类规则链路没有 system 概念，置 False 而不是假装支持。
    system_prompt: bool = False
    # 多轮历史是否参与生成。False 表示「可以记录，但不影响回复」。
    multi_turn: bool = False


class NullProvider:
    """未配置任何模型时的占位：明确不可用，不假装能跑。"""

    name = "null"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def available(self) -> bool:
        return False

    def capabilities(self) -> ModelCaps:
        return ModelCaps()

    def chat(self, req: Any) -> Any:
        raise ProviderError("未配置模型 provider；在 models.providers 中启用一个后重试")

    def stream(self, req: Any) -> Iterator[Any]:
        raise ProviderError("未配置模型 provider，无法流式生成")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise ProviderError("未配置嵌入模型")

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        raise ProviderError("未配置重排模型")

    def __repr__(self) -> str:
        return "<NullProvider available=False>"
