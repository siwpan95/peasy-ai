"""local_tiny：把现有 AICore（规则 / 记忆 / 马尔科夫 / TextCNN）包装成 provider。"""
from __future__ import annotations

from typing import Any, Iterator, Sequence

from ..base import ModelCaps
from ..types import ChatDelta, ChatRequest, ChatResponse, Message, Usage
from ..usage import estimate_messages_tokens, estimate_tokens


class LocalTinyProvider:
    name = "local_tiny"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})
        self.model = str(self.config.get("model", "local-tiny"))
        self._core = None

    def available(self) -> bool:
        return True

    def capabilities(self) -> ModelCaps:
        return ModelCaps(
            context_window=int(self.config.get("context_window", 4096)),
            tools=False,
            streaming=True,
            json_schema=False,
            embeddings=False,
            rerank=False,
        )

    def _ensure_core(self):
        if self._core is None:
            from ...ai.core import AICore

            path = self.config.get("legacy_config")
            self._core = AICore(path) if path else AICore()
        return self._core

    def _last_user(self, req: ChatRequest) -> str:
        for message in reversed(req.messages):
            if message.role == "user":
                return message.content
        return ""

    def chat(self, req: ChatRequest) -> ChatResponse:
        core = self._ensure_core()
        prompt = self._last_user(req)
        source = ""
        # 走 respond_with_detail，拿回 pipeline 判定的来源（规则/记忆/兜底），
        # 以便在 API 响应里区分「规则命中」与「模型生成」（2026-12-07）。
        try:
            detail = core.respond_with_detail(prompt)
            text, source = detail.reply, (detail.source or "")
        except AttributeError:
            text = core.respond(prompt)
        prompt_tokens = estimate_messages_tokens(req.messages)
        completion_tokens = estimate_tokens(text)
        return ChatResponse(
            message=Message(role="assistant", content=text),
            usage=Usage(prompt_tokens, completion_tokens),
            model=req.model or self.model,
            finish_reason="stop",
            raw={"source": source, "provider": self.name} if source else None,
        )

    def stream(self, req: ChatRequest) -> Iterator[ChatDelta]:
        response = self.chat(req)
        yield ChatDelta(content=response.message.content)
        yield ChatDelta(finish_reason="stop")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        from ...kernel.errors import ProviderError

        raise ProviderError("local_tiny 不支持嵌入")

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        from ...kernel.errors import ProviderError

        raise ProviderError("local_tiny 不支持重排")

    def __repr__(self) -> str:
        return f"<LocalTinyProvider model={self.model}>"
