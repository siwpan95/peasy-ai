"""Ollama 原生 provider：/api/chat、/api/embed，流式为 NDJSON。"""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any, Iterator, Sequence

from ...kernel.errors import ProviderError
from ..base import ModelCaps
from ..toolcall import to_openai_tools
from ..types import ChatDelta, ChatRequest, ChatResponse, Message, Usage
from ..usage import cost_of, estimate_messages_tokens, estimate_tokens


class OllamaProvider:
    name = "ollama"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})
        self.base_url = str(self.config.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
        self.model = str(self.config.get("model", "qwen3:8b"))
        self.timeout = float(self.config.get("timeout_s", 120))

    def available(self) -> bool:
        return bool(self.base_url)

    def capabilities(self) -> ModelCaps:
        return ModelCaps(
            context_window=int(self.config.get("context_window", 32768)),
            tools=bool(self.config.get("tools", True)),
            streaming=True,
            json_schema=False,
            embeddings=True,
            rerank=False,
        )

    def _open(self, path: str, payload: dict):
        url = f"{self.base_url}{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:500]
            raise ProviderError(
                f"HTTP {exc.code}：{body}",
                details={"status": exc.code, "url": url, "retryable": exc.code == 429 or exc.code >= 500},
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise ProviderError(f"连接失败：{exc}", details={"url": url, "retryable": True}) from exc

    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        options = {
            "temperature": req.temperature,
        }
        if req.max_tokens:
            options["num_predict"] = req.max_tokens
        if req.top_p != 1.0:
            options["top_p"] = req.top_p
        if req.stop:
            options["stop"] = req.stop
        payload: dict[str, Any] = {
            "model": req.model or self.model,
            "messages": [message.to_dict() for message in req.messages],
            "stream": stream,
            "options": options,
        }
        tools = to_openai_tools(req.tools)
        if tools:
            payload["tools"] = tools
        if req.response_format:
            if req.response_format.get("type") == "json_object":
                payload["format"] = "json"
            elif req.response_format.get("type") == "json_schema":
                schema = (req.response_format.get("json_schema") or {}).get("schema")
                if schema:
                    payload["format"] = schema
        return payload

    def chat(self, req: ChatRequest) -> ChatResponse:
        response = self._open("/api/chat", self._payload(req, stream=False))
        try:
            data = json.loads(response.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"响应不是合法 JSON：{exc}") from exc
        finally:
            response.close()
        message = data.get("message") or {}
        content = message.get("content") or ""
        usage = Usage(
            prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(data.get("eval_count", 0) or 0),
        )
        if not usage.prompt_tokens:
            usage.prompt_tokens = estimate_messages_tokens(req.messages)
        if not usage.completion_tokens:
            usage.completion_tokens = estimate_tokens(content)
        if not usage.total_tokens:
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        usage.cost = cost_of(usage, self.config)
        return ChatResponse(
            message=Message(role="assistant", content=content),
            usage=usage,
            model=str(data.get("model") or self.model),
            finish_reason="stop" if data.get("done") else "length",
            raw=data,
        )

    def stream(self, req: ChatRequest) -> Iterator[ChatDelta]:
        response = self._open("/api/chat", self._payload(req, stream=True))
        try:
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                message = data.get("message") or {}
                yield ChatDelta(
                    content=message.get("content") or "",
                    finish_reason="stop" if data.get("done") else None,
                )
        finally:
            response.close()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            response = self._open("/api/embed", {"model": self.config.get("embedding_model") or self.model,
                                                  "input": list(texts)})
            try:
                data = json.loads(response.read().decode("utf-8"))
            finally:
                response.close()
            embeddings = data.get("embeddings")
            if embeddings:
                return [list(vector) for vector in embeddings]
        except ProviderError:
            pass
        # 旧接口回退：逐条 /api/embeddings
        vectors: list[list[float]] = []
        for text in texts:
            response = self._open("/api/embeddings", {"model": self.model, "prompt": text})
            try:
                data = json.loads(response.read().decode("utf-8"))
            finally:
                response.close()
            vectors.append(list(data.get("embedding") or []))
        return vectors

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        raise ProviderError("Ollama 不提供重排接口")

    def __repr__(self) -> str:
        return f"<OllamaProvider base={self.base_url} model={self.model}>"
