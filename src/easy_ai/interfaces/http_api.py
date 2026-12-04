"""HTTP 基座：请求/响应对象、路由、鉴权、体积上限、错误映射。

为什么不用 FastAPI：零依赖是底线（`pip install peasy-ai` 不带任何 web 框架），
标准库 `http.server` 足够跑单机服务与 OpenAI 兼容层。真要上生产，前置反向代理
即可，不需要把框架塞进核心包。

安全默认：
- 非回环地址且没有 token → **拒绝启动**（不是启动后警告）；
- 请求体有上限，超了返回 413，不静默截断；
- 错误统一 ``{"error": {"code", "message", "type"}}``，HTTP 状态取 ``PeasyError.http_status``。
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Pattern, Tuple
from urllib.parse import parse_qs, urlsplit

from ..kernel.errors import ConfigError, PeasyError
from ..kernel.version import VERSION

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "")


class BadRequest(PeasyError):
    code = "BAD_REQUEST"
    http_status = 400


class Unauthorized(PeasyError):
    code = "UNAUTHORIZED"
    http_status = 401


class NotFound(PeasyError):
    code = "NOT_FOUND"
    http_status = 404


class MethodNotAllowed(PeasyError):
    code = "METHOD_NOT_ALLOWED"
    http_status = 405


class PayloadTooLarge(PeasyError):
    code = "PAYLOAD_TOO_LARGE"
    http_status = 413


@dataclass
class HttpRequest:
    method: str
    path: str
    query: Dict[str, List[str]] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    client: str = ""

    def header(self, name: str, default: str = "") -> str:
        return self.headers.get(name.lower(), default)

    def json(self) -> Any:
        if not self.body:
            return {}
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise BadRequest(f"请求体不是合法 JSON：{exc}") from exc

    def bearer(self) -> str:
        value = self.header("authorization")
        if value.lower().startswith("bearer "):
            return value[7:].strip()
        return ""

    def query_one(self, name: str, default: str = "") -> str:
        values = self.query.get(name) or []
        return values[0] if values else default


@dataclass
class HttpResponse:
    status: int = 200
    headers: Dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    stream: Optional[Iterator[bytes]] = None
    stream_headers: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def json(cls, payload: Any, status: int = 200) -> "HttpResponse":
        return cls(
            status=status,
            headers={"Content-Type": "application/json; charset=utf-8"},
            body=json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
        )

    @classmethod
    def text(cls, text: str, status: int = 200, content_type: str = "text/plain; charset=utf-8") -> "HttpResponse":
        return cls(status=status, headers={"Content-Type": content_type}, body=str(text).encode("utf-8"))

    @classmethod
    def html(cls, html: str, status: int = 200) -> "HttpResponse":
        return cls(status=status, headers={"Content-Type": "text/html; charset=utf-8"}, body=html.encode("utf-8"))

    @classmethod
    def sse(cls, chunks: Iterator[bytes]) -> "HttpResponse":
        return cls(
            status=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache",
                     "Connection": "close", "X-Accel-Buffering": "no"},
            stream=chunks,
        )


Handler = Callable[..., Any]


@dataclass
class Route:
    method: str
    pattern: Pattern[str]
    handler: Handler
    template: str


class Router:
    def __init__(self) -> None:
        self._routes: List[Route] = []

    def add(self, method: str, template: str, handler: Handler) -> None:
        regex = "^" + re.sub(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", r"(?P<\1>[^/]+)", template.rstrip("/") or "/") + "$"
        self._routes.append(Route(method.upper(), re.compile(regex), handler, template))

    def match(self, method: str, path: str) -> Tuple[Handler, Dict[str, str]]:
        clean = path.rstrip("/") or "/"
        path_matched = False
        for route in self._routes:
            found = route.pattern.match(clean)
            if not found:
                continue
            path_matched = True
            if route.method == method.upper():
                return route.handler, {key: value for key, value in found.groupdict().items()}
        if path_matched:
            raise MethodNotAllowed(f"{method} 不支持：{path}")
        raise NotFound(f"未知路径：{path}")

    def describe(self) -> List[Dict[str, str]]:
        return [{"method": route.method, "path": route.template} for route in self._routes]


class App:
    """路由 + 鉴权 + 体积限制 + 错误映射，可脱离 HTTP 服务器单测。"""

    def __init__(
        self,
        router: Router,
        *,
        token: str = "",
        max_body_bytes: int = 1_048_576,
        cors: str = "",
        server_name: str = "peasy-ai",
    ) -> None:
        self.router = router
        self.token = str(token or "")
        self.max_body_bytes = int(max_body_bytes)
        self.cors = str(cors or "")
        self.server_name = server_name
        self.version = VERSION
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "errors": 0}

    # ------------------------------------------------------------------
    def _authorized(self, request: HttpRequest) -> bool:
        if not self.token:
            return True
        return request.bearer() == self.token

    def handle(self, request: HttpRequest) -> HttpResponse:
        with self._lock:
            self.stats["requests"] += 1
        if len(request.body) > self.max_body_bytes:
            return self._error(PayloadTooLarge(f"请求体超过 {self.max_body_bytes} 字节"))
        if request.method == "OPTIONS":
            return self._cors(HttpResponse(status=204))

        try:
            # 直接构造 HttpRequest 时可能把 query 拼在 path 上，这里剥掉
            if "?" in request.path:
                request.path = request.path.split("?", 1)[0]
            if not self._authorized(request):
                raise Unauthorized("缺少或错误的 Bearer token")
            handler, params = self.router.match(request.method, request.path)
            result = handler(request, **params)
        except PeasyError as exc:
            with self._lock:
                self.stats["errors"] += 1
            return self._error(exc)
        except Exception as exc:  # 未预期异常也要给结构化响应，不泄露栈
            with self._lock:
                self.stats["errors"] += 1
            return self._cors(
                HttpResponse.json(
                    {"error": {"code": "INTERNAL", "message": str(exc)[:200], "type": "internal_error"}},
                    status=500,
                )
            )
        return self._cors(self._normalize(result))

    # ------------------------------------------------------------------
    def _normalize(self, result: Any) -> HttpResponse:
        if isinstance(result, HttpResponse):
            return result
        if isinstance(result, (dict, list)):
            return HttpResponse.json(result)
        if isinstance(result, tuple) and len(result) == 2:
            payload, status = result
            return HttpResponse.json(payload, status=int(status))
        return HttpResponse.text(str(result or ""))

    def _error(self, exc: PeasyError) -> HttpResponse:
        payload = {
            "error": {
                "code": exc.code,
                "message": exc.message,
                "type": "invalid_request_error" if exc.http_status < 500 else "server_error",
                "details": exc.details,
            }
        }
        return self._cors(HttpResponse.json(payload, status=exc.http_status))

    def _cors(self, response: HttpResponse) -> HttpResponse:
        if self.cors:
            response.headers.setdefault("Access-Control-Allow-Origin", self.cors)
            response.headers.setdefault("Access-Control-Allow-Headers", "Authorization, Content-Type, Last-Event-ID")
            response.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        return response

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.server_name,
            "version": self.version,
            "auth": bool(self.token),
            "max_body_bytes": self.max_body_bytes,
            "routes": self.router.describe(),
            "stats": dict(self.stats),
        }


def assert_bind_safe(host: str, token: str) -> None:
    """非回环地址没有 token 就拒绝启动 —— 这不是警告，是配置错误。"""
    if str(host) in LOCAL_HOSTS:
        return
    if not str(token or "").strip():
        raise ConfigError(
            f"监听 {host} 且未设置 server.token：拒绝启动。"
            "请设置 token（或 --token）后重试，或改用 127.0.0.1"
        )


def make_http_server(app: App, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"peasy-ai/{app.version}"

        def _read_body(self) -> bytes:
            length = self.headers.get("Content-Length")
            if not length:
                return b""
            try:
                size = int(length)
            except ValueError as exc:
                raise BadRequest("Content-Length 非法") from exc
            if size > app.max_body_bytes:
                raise PayloadTooLarge(f"请求体超过 {app.max_body_bytes} 字节")
            return self.rfile.read(size)

        def _dispatch(self, method: str) -> None:
            parts = urlsplit(self.path)
            request = HttpRequest(
                method=method,
                path=parts.path or "/",
                query=parse_qs(parts.query),
                headers={key.lower(): value for key, value in self.headers.items()},
                body=b"",
                client=self.client_address[0] if self.client_address else "",
            )
            try:
                request.body = self._read_body()
            except PeasyError as exc:
                self._send(app._error(exc))
                return
            response = app.handle(request)
            if response.stream is not None:
                self._stream(response)
                return
            self._send(response)

        def _send(self, response: HttpResponse) -> None:
            payload = response.body
            self.send_response(response.status)
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if payload and self.command != "HEAD":
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    return

        def _stream(self, response: HttpResponse) -> None:
            self.send_response(response.status)
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            assert response.stream is not None
            try:
                for chunk in response.stream:
                    if not chunk:
                        continue
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                # 客户端断开：生成仍在后台继续，可用 /v1/streams/{id} 续传
                return

        def do_GET(self):  # noqa: N802
            self._dispatch("GET")

        def do_POST(self):  # noqa: N802
            self._dispatch("POST")

        def do_HEAD(self):  # noqa: N802
            self._dispatch("HEAD")

        def do_OPTIONS(self):  # noqa: N802
            self._dispatch("OPTIONS")

        def log_message(self, *args):  # 静默；需要日志时接事件总线
            pass

    server = ThreadingHTTPServer((host, int(port)), _Handler)
    server.daemon_threads = True
    return server


__all__ = [
    "App",
    "BadRequest",
    "HttpRequest",
    "HttpResponse",
    "MethodNotAllowed",
    "NotFound",
    "PayloadTooLarge",
    "Router",
    "Unauthorized",
    "assert_bind_safe",
    "make_http_server",
]
