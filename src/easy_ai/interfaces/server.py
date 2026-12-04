"""HTTP 服务装配：OpenAI 兼容接口 + 调试面板 + trace 查询。

请求路径上的顺序是刻意的：
``解析 → 输入护栏 → 模型 → 输出护栏 → 响应``。
护栏放在模型之前，注入话术连 provider 都不会碰到；输出护栏在返回前，
避免把 PII 写进调用方日志。

流式请求的生成跑在独立线程里，事件先进 ``StreamStore``，连接只是读者，
因此客户端断开不会中断生成，可用 ``GET /v1/streams/{id}`` 带 ``Last-Event-ID`` 续接。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional

from ..guardrails import GuardChain
from ..kernel.errors import PolicyDenied, ProviderError
from ..kernel.version import VERSION
from ..models import ChatRequest, ChatResponse, ModelRouter
from ..telemetry import Metrics, Tracer, tracer_from_config
from ..telemetry.exporters import JsonlExporter, MemoryExporter
from . import openai_api, web
from .http_api import App, BadRequest, HttpResponse, HttpRequest, NotFound, Router, make_http_server
from .streams import StreamStore


class ApiServer:
    def __init__(
        self,
        config: Any,
        *,
        models: Optional[ModelRouter] = None,
        guards: Optional[GuardChain] = None,
        tracer: Optional[Tracer] = None,
        metrics: Optional[Metrics] = None,
        token: Optional[str] = None,
    ) -> None:
        self.config = config
        self.models = models or ModelRouter(config)
        self.guards = guards or GuardChain.from_config(config)
        self.tracer = tracer or tracer_from_config(config)
        self.metrics = metrics or Metrics()
        self.streams = StreamStore(ttl_s=float(config.get("server.stream_ttl_s", 120) or 120))
        self.stream_timeout = float(config.get("server.stream_wait_s", 15) or 15)
        self.web_enabled = bool(config.get("server.web", True))

        token = str(
            token
            if token is not None
            else (config.get("server.token", "") or os.environ.get("PEASY_SERVER_TOKEN", "") or "")
        )
        self.router = Router()
        self._routes()
        self.app = App(
            self.router,
            token=token,
            max_body_bytes=int(config.get("server.max_body_bytes", 1_048_576) or 1_048_576),
            cors=str(config.get("server.cors", "") or ""),
        )
        self.httpd = None

    # ------------------------------------------------------------------
    def _routes(self) -> None:
        self.router.add("GET", "/health", lambda request: {"status": "ok", "version": VERSION})
        self.router.add("GET", "/", self._index)
        self.router.add("GET", "/ui", self._index)
        self.router.add("GET", "/v1/info", lambda request: self.app.describe())
        self.router.add("GET", "/v1/models", self._models)
        self.router.add("POST", "/v1/chat/completions", self._chat)
        self.router.add("POST", "/v1/embeddings", self._embeddings)
        self.router.add("GET", "/v1/streams/{stream_id}", self._resume_stream)
        self.router.add("GET", "/v1/traces", self._traces)

    # ------------------------------------------------------------------
    def _index(self, request: HttpRequest) -> HttpResponse:
        if not self.web_enabled:
            raise NotFound("Web UI 未启用（server.web=false）")
        return HttpResponse.html(web.index_html())

    def _models(self, request: HttpRequest) -> Dict[str, Any]:
        rows = self.models.describe()
        # 只列已启用的 provider：把未启用的模型暴露出去，客户端会照着调用然后失败
        enabled = [row for row in rows if row.get("enabled")] or rows
        return openai_api.models_payload(enabled)

    # ------------------------------------------------------------------
    def _chat(self, request: HttpRequest) -> HttpResponse:
        payload = request.json()
        try:
            chat_request = openai_api.to_chat_request(payload)
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc

        chat_request = self._guard_input(chat_request)
        if chat_request.stream:
            return self._stream_chat(chat_request)

        started = time.perf_counter()
        with self.tracer.span("chat", "chat", **{"gen_ai.operation.name": "chat", "gen_ai.system": "peasy"}):
            try:
                response = self.models.chat(chat_request)
            except ProviderError as exc:
                raise BadRequest(f"模型调用失败：{exc.message}", details=exc.details) from exc
            self._guard_output(response)
        elapsed = (time.perf_counter() - started) * 1000
        self.metrics.observe("chat.latency_ms", elapsed)
        self.metrics.inc("chat.requests")
        return HttpResponse.json(
            openai_api.to_openai_response(response, model=chat_request.model or response.model or "")
        )

    def _guard_input(self, chat_request: ChatRequest) -> ChatRequest:
        last_user = next((msg for msg in reversed(chat_request.messages) if msg.role == "user"), None)
        if last_user is None:
            return chat_request
        decision = self.guards.check_input(last_user.content, source="user")
        if decision.action == "deny":
            self.metrics.inc("guard.denied")
            raise PolicyDenied(f"输入被护栏拒绝：{decision.reason}", details=decision.details)
        if decision.action == "transform" and isinstance(decision.transformed, str):
            last_user.content = decision.transformed
            self.metrics.inc("guard.transformed")
        return chat_request

    def _guard_output(self, response: ChatResponse) -> None:
        decision = self.guards.check_output(response.message.content or "")
        if decision.action == "deny":
            self.metrics.inc("guard.denied")
            raise PolicyDenied(f"输出被护栏拒绝：{decision.reason}", details=decision.details)
        if decision.action == "transform" and isinstance(decision.transformed, str):
            response.message.content = decision.transformed

    # ------------------------------------------------------------------
    def _stream_chat(self, chat_request: ChatRequest) -> HttpResponse:
        stream_id = self.streams.open("chat")
        chunk_id = f"chatcmpl-{stream_id}"
        created = int(time.time())
        model_name = chat_request.model or str(self.config.get("models.default", "peasy"))
        self.metrics.inc("chat.streams")

        def produce() -> None:
            first = True
            pieces: List[str] = []
            try:
                for delta in self.models.stream(chat_request):
                    if delta.content:
                        pieces.append(delta.content)
                    payload = openai_api.chunk_payload(
                        delta, chunk_id=chunk_id, created=created, model=model_name, first=first
                    )
                    first = False
                    self.streams.append(stream_id, json.dumps(payload, ensure_ascii=False))
                decision = self.guards.check_output("".join(pieces))
                if decision.action == "deny":
                    self.streams.append(
                        stream_id,
                        json.dumps({"error": {"code": "POLICY_DENIED", "message": decision.reason}}, ensure_ascii=False),
                    )
                self.streams.append(stream_id, "[DONE]")
                self.streams.finish(stream_id)
                self.metrics.inc("chat.stream_done")
            except Exception as exc:  # 生成线程不能静默死掉
                self.streams.append(
                    stream_id,
                    json.dumps({"error": {"code": "STREAM_ERROR", "message": str(exc)[:200]}}, ensure_ascii=False),
                )
                self.streams.finish(stream_id, error=str(exc))
                self.metrics.inc("chat.stream_error")

        threading.Thread(target=produce, name=f"peasy-stream-{stream_id}", daemon=True).start()
        return HttpResponse.sse(self._sse_iter(stream_id, 0))

    def _sse_iter(self, stream_id: str, from_index: int) -> Iterator[bytes]:
        index = max(0, int(from_index))
        while True:
            chunks = self.streams.read(stream_id, from_index=index, timeout_s=self.stream_timeout)
            if chunks is None:
                return
            if not chunks:
                state = self.streams.state(stream_id)
                if not state.get("exists") or state.get("done"):
                    return
                continue
            for chunk in chunks:
                index = chunk.index + 1
                yield chunk.sse()
            state = self.streams.state(stream_id)
            if state.get("done"):
                tail = self.streams.read(stream_id, from_index=index, timeout_s=0.05) or []
                for chunk in tail:
                    index = chunk.index + 1
                    yield chunk.sse()
                return

    def _resume_stream(self, request: HttpRequest, stream_id: str) -> HttpResponse:
        header = request.header("last-event-id") or request.query_one("last_event_id")
        try:
            last = int(header) if str(header).strip() else -1
        except ValueError as exc:
            raise BadRequest(f"Last-Event-ID 必须是整数：{header}") from exc
        if not self.streams.state(stream_id).get("exists"):
            raise NotFound(f"没有这个流：{stream_id}（已过期或从未创建）")
        return HttpResponse.sse(self._sse_iter(stream_id, last + 1))

    # ------------------------------------------------------------------
    def _embeddings(self, request: HttpRequest) -> Dict[str, Any]:
        payload = request.json()
        try:
            texts = openai_api.parse_embeddings(payload)
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        model = str(payload.get("model") or "peasy-embed")
        try:
            vectors = self.models.embed(texts)
        except ProviderError as exc:
            raise BadRequest(f"嵌入调用失败：{exc.message}", details=exc.details) from exc
        return openai_api.embeddings_payload(vectors, model=model)

    def _traces(self, request: HttpRequest) -> Dict[str, Any]:
        limit = max(1, min(200, int(request.query_one("limit", "50") or 50)))
        exporter = self.tracer.exporter
        spans: List[Dict[str, Any]] = []
        if isinstance(exporter, MemoryExporter):
            spans = [span.to_dict() for span in exporter.all()[-limit:]]
        elif isinstance(exporter, JsonlExporter) and exporter.path.is_file():
            lines = exporter.path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
            for line in lines:
                try:
                    spans.append(json.loads(line))
                except ValueError:
                    continue
        return {"spans": spans, "count": len(spans), "telemetry": getattr(exporter, "name", "null")}

    # ------------------------------------------------------------------
    def serve_forever(self, host: Optional[str] = None, port: Optional[int] = None) -> None:
        bind_host = host or str(self.config.get("server.host", "127.0.0.1"))
        bind_port = int(port if port is not None else self.config.get("server.port", 8765))
        self.httpd = make_http_server(self.app, bind_host, bind_port)
        try:
            self.httpd.serve_forever()
        finally:
            self.close()

    def serve_background(self, host: Optional[str] = None, port: Optional[int] = None):
        """测试与非阻塞启动用；返回 (server, thread)。"""
        bind_host = host or str(self.config.get("server.host", "127.0.0.1"))
        bind_port = int(port if port is not None else 0)
        self.httpd = make_http_server(self.app, bind_host, bind_port)
        thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        thread.start()
        return self.httpd, thread

    def close(self) -> None:
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
            except Exception:
                pass
            try:
                self.httpd.server_close()
            except Exception:
                pass
            self.httpd = None

    @property
    def base_url(self) -> str:
        if self.httpd is None:
            return ""
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"


__all__ = ["ApiServer"]
