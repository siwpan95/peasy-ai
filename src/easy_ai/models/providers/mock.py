"""Mock provider：离线、确定性，用于测试与演示。"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Iterator, List, Sequence

from ..base import ModelCaps
from ..types import ChatDelta, ChatRequest, ChatResponse, Message, Usage
from ..usage import estimate_messages_tokens, estimate_tokens

_WORD = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def _default_for(schema: dict) -> Any:
    kind = schema.get("type")
    if kind == "object":
        required = schema.get("required") or list((schema.get("properties") or {}).keys())
        props = schema.get("properties") or {}
        return {key: _default_for(props.get(key, {})) for key in required}
    if kind == "array":
        return []
    if kind == "integer":
        return 0
    if kind == "number":
        return 0.0
    if kind == "boolean":
        return False
    if kind == "null":
        return None
    return ""


class MockProvider:
    name = "mock"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})
        self.model = str(self.config.get("model", "mock-1"))
        self.prefix = str(self.config.get("prefix", ""))
        self.dim = int(self.config.get("embedding_dim", 16))

    def available(self) -> bool:
        return True

    def capabilities(self) -> ModelCaps:
        return ModelCaps(
            context_window=int(self.config.get("context_window", 8192)),
            tools=True,
            streaming=True,
            json_schema=True,
            embeddings=True,
            rerank=True,
        )

    def _reply(self, req: ChatRequest) -> str:
        last_user = ""
        for message in reversed(req.messages):
            if message.role == "user":
                last_user = message.content
                break
        if req.response_format and req.response_format.get("type") == "json_schema":
            schema = (req.response_format.get("json_schema") or {}).get("schema", {})
            return json.dumps(_default_for(schema), ensure_ascii=False)
        return f"{self.prefix}{last_user}" if last_user else f"{self.prefix}(empty)"

    def chat(self, req: ChatRequest) -> ChatResponse:
        text = self._reply(req)
        prompt_tokens = estimate_messages_tokens(req.messages)
        completion_tokens = estimate_tokens(text)
        return ChatResponse(
            message=Message(role="assistant", content=text),
            usage=Usage(prompt_tokens, completion_tokens),
            model=req.model or self.model,
            finish_reason="stop",
        )

    def stream(self, req: ChatRequest) -> Iterator[ChatDelta]:
        text = self._reply(req)
        size = max(1, math.ceil(len(text) / 3))
        for index in range(0, len(text), size):
            yield ChatDelta(content=text[index:index + size])
        yield ChatDelta(finish_reason="stop")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = [digest[i] / 255.0 - 0.5 for i in range(self.dim)]
            norm = math.sqrt(sum(value * value for value in raw)) or 1.0
            vectors.append([round(value / norm, 6) for value in raw])
        return vectors

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        query_terms = set(_WORD.findall(query.lower()))
        scores = []
        for doc in docs:
            doc_terms = set(_WORD.findall(doc.lower()))
            if not query_terms or not doc_terms:
                scores.append(0.0)
                continue
            overlap = len(query_terms & doc_terms)
            scores.append(round(overlap / len(query_terms), 4))
        return scores

    def __repr__(self) -> str:
        return f"<MockProvider model={self.model}>"
