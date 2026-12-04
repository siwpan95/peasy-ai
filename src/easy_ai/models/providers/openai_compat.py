"""OpenAI 兼容 provider：只用标准库发 HTTP，覆盖 OpenAI / DeepSeek / Qwen /
vLLM / LM Studio / Ollama 的 /v1 兼容层。"""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any, Iterator, List, Sequence

from ...kernel.errors import ProviderError
from ..base import ModelCaps
from ..toolcall import parse_tool_calls, to_openai_tools
from ..types import ChatDelta, ChatRequest, ChatResponse, Message, Usage
from ..usage import cost_of, estimate_messages_tokens, estimate_tokens


def _normalize_base(base_url: str) -> str:
    base = (base_url or "").rstrip("/")
    if not base:
        return ""
    if not base.endswith("/v1"):
        base += "/v1"
    return base


class OpenAICompatProvider:
    name = "openai_compat"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})
        self.base_url = _normalize_base(str(self.config.get("base_url", "")))
        self.api_key = str(self.config.get("api_key", "") or "")
        self.model = str(self.config.get("model", ""))
        self.timeout = float(self.config.get("timeout_s", 60))
        self.headers = dict(self.config.get("headers", {}) or {})

    # ------------------------------------------------------------------
    # 能力与健康
    # ------------------------------------------------------------------
    def available(self) -> bool:
        if not self.base_url:
            return False
        if self.api_key:
            return True
        return "127.0.0.1" in self.base_url or "localhost" in self.base_url

    def capabilities(self) -> ModelCaps:
        return ModelCaps(
            context_window=int(self.config.get("context_window", 128000)),
            tools=bool(self.config.get("tools", True)),
            streaming=True,
            json_schema=bool(self.config.get("json_schema", True)),
            embeddings=bool(self.config.get("embeddings", True)),
            rerank=False,
        )

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------
    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.headers)
        return headers

    def _open(self, path: str, payload: dict):
        url = f"{self.base_url}{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:500]
            retryable = exc.code == 429 or exc.code >= 500
            raise ProviderError(
                f"HTTP {exc.code}：{body}",
                details={"status": exc.code, "url": url, "retryable": retryable},
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise ProviderError(
                f"连接失败：{exc}",
                details={"url": url, "retryable": True},
            ) from exc

    def _post_json(self, path: str, payload: dict) -> dict:
        response = self._open(path, payload)
        try:
            raw = response.read()
        finally:
            response.close()
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"响应不是合法 JSON：{exc}") from exc

    # ------------------------------------------------------------------
    # 对话
    # ------------------------------------------------------------------
    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        payload: dict[str, Any] = {
            "model": req.model or self.model,
            "messages": [message.to_dict() for message in req.messages],
            "temperature": req.temperature,
            "stream": stream,
        }
        if req.top_p != 1.0:
            payload["top_p"] = req.top_p
        if req.max_tokens:
            payload["max_tokens"] = req.max_tokens
        if req.stop:
            payload["stop"] = req.stop
        if req.seed is not None:
            payload["seed"] = req.seed
        if req.response_format:
            payload["response_format"] = req.response_format
        tools = to_openai_tools(req.tools)
        if tools:
            payload["tools"] = tools
        return payload

    def chat(self, req: ChatRequest) -> ChatResponse:
        payload = self._payload(req, stream=False)
        data = self._post_json("/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("响应缺少 choices", details={"raw": data})
        choice = choices[0]
        source = choice.get("message") or {}
        content = source.get("content") or ""
        tool_calls = parse_tool_calls(source.get("tool_calls"))
        raw_usage = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
            total_tokens=int(raw_usage.get("total_tokens", 0) or 0),
        )
        usage.cost = cost_of(usage, self.config)
        if not usage.prompt_tokens:
            usage.prompt_tokens = estimate_messages_tokens(req.messages)
        if not usage.completion_tokens:
            usage.completion_tokens = estimate_tokens(content)
        if not usage.total_tokens:
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        return ChatResponse(
            message=Message(role="assistant", content=content, tool_calls=[call.to_dict() for call in tool_calls]),
            usage=usage,
            model=str(data.get("model") or payload["model"]),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            tool_calls=tool_calls,
            raw=data,
        )

    def stream(self, req: ChatRequest) -> Iterator[ChatDelta]:
        payload = self._payload(req, stream=True)
        response = self._open("/chat/completions", payload)
        try:
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_text = line[5:].strip()
                if data_text == "[DONE]":
                    break
                try:
                    data = json.loads(data_text)
                except json.JSONDecodeError:
                    continue
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                yield ChatDelta(
                    content=delta.get("content") or "",
                    tool_call=delta.get("tool_calls"),
                    finish_reason=choices[0].get("finish_reason"),
                )
        finally:
            response.close()

    # ------------------------------------------------------------------
    # 嵌入
    # ------------------------------------------------------------------
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        payload = {"model": self.config.get("embedding_model") or self.model, "input": list(texts)}
        data = self._post_json("/embeddings", payload)
        rows = sorted(data.get("data") or [], key=lambda row: row.get("index", 0))
        if len(rows) != len(texts):
            raise ProviderError("嵌入返回数量与输入不一致", details={"expected": len(texts), "got": len(rows)})
        return [list(row.get("embedding") or []) for row in rows]

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        raise ProviderError("OpenAI 兼容接口不提供重排；请配置专用 reranker")

    def __repr__(self) -> str:
        return f"<OpenAICompatProvider base={self.base_url} model={self.model}>"
