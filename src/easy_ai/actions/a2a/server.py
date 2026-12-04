"""A2A 服务端：卡片端点 + JSON-RPC（message/send / tasks/get / tasks/cancel）。

同步执行模型：``runner`` 返回即任务完成。之所以不在这里开线程池，是因为
「异步任务 + 流式」需要与 P7 的 HTTP 层一起设计（SSE 连接生命周期、取消传播），
现在做一个半成品的异步只会制造状态不一致。

``handle_http`` 是纯函数（方法 + 路径 + 请求体 → 状态码/头/体），
所以可以不起服务器就把协议测干净；``make_handler`` 才把它接到标准库 HTTP 上。
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional, Tuple

from ...kernel.errors import ProtocolError
from .card import CARD_PATHS, AgentCard

Runner = Callable[[str, Dict[str, Any]], str]

_ERRORS = {
    -32600: "请求不合法",
    -32601: "方法不存在",
    -32602: "参数不合法",
    -32001: "任务不存在",
    -32002: "任务状态不支持该操作",
}


class A2AServer:
    def __init__(
        self,
        runner: Runner,
        *,
        card: AgentCard,
        name: str = "peasy-ai",
        version: str = "1.0.0",
    ) -> None:
        card.validate()
        self.runner = runner
        self._card = card
        self.name = name
        self.version = version
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def card_dict(self) -> Dict[str, Any]:
        return self._card.to_dict()

    def _task_view(self, task: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "kind": "task",
            "id": task["id"],
            "contextId": task.get("contextId", ""),
            "status": dict(task["status"]),
            "artifacts": list(task.get("artifacts") or []),
        }

    # ------------------------------------------------------------------
    def _message_send(self, params: Dict[str, Any]) -> Dict[str, Any]:
        message = params.get("message")
        if not isinstance(message, dict):
            raise ProtocolError("message/send 缺少 message 对象", details={"code": -32602})
        text = _parts_to_text(message.get("parts") or [])
        context_id = str(message.get("contextId") or params.get("contextId") or uuid.uuid4().hex[:12])
        task_id = str(message.get("taskId") or uuid.uuid4().hex[:12])
        started = time.time()

        try:
            output = self.runner(text, {"context_id": context_id, "task_id": task_id})
            status = {
                "state": "completed",
                "timestamp": _iso(started),
                "message": {
                    "role": "agent",
                    "parts": [{"kind": "text", "text": str(output)}],
                    "messageId": f"{task_id}-reply",
                },
            }
            artifacts = [
                {
                    "artifactId": f"{task_id}-artifact",
                    "name": "response",
                    "parts": [{"kind": "text", "text": str(output)}],
                }
            ]
        except Exception as exc:  # 任务失败要如实返回，而不是 500 掉线
            status = {
                "state": "failed",
                "timestamp": _iso(started),
                "message": {
                    "role": "agent",
                    "parts": [{"kind": "text", "text": str(exc)}],
                    "messageId": f"{task_id}-error",
                },
            }
            artifacts = []

        task = {"id": task_id, "contextId": context_id, "status": status, "artifacts": artifacts}
        with self._lock:
            self._tasks[task_id] = task
        return self._task_view(task)

    def _tasks_get(self, params: Dict[str, Any]) -> Dict[str, Any]:
        task_id = str(params.get("id") or params.get("taskId") or "")
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            raise ProtocolError("任务不存在", details={"code": -32001, "id": task_id})
        return self._task_view(task)

    def _tasks_cancel(self, params: Dict[str, Any]) -> Dict[str, Any]:
        task_id = str(params.get("id") or params.get("taskId") or "")
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise ProtocolError("任务不存在", details={"code": -32001, "id": task_id})
            state = task["status"].get("state")
            if state in ("completed", "failed", "canceled"):
                raise ProtocolError(
                    f"任务已处于 {state}，无法取消", details={"code": -32002, "state": state}
                )
            task["status"]["state"] = "canceled"
        return self._task_view(task)

    # ------------------------------------------------------------------
    def handle(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        request_id = payload.get("id")
        method = str(payload.get("method") or "")
        params = payload.get("params") or {}
        if not isinstance(params, dict):
            params = {}
        handlers = {
            "message/send": self._message_send,
            "tasks/get": self._tasks_get,
            "tasks/cancel": self._tasks_cancel,
        }
        handler = handlers.get(method)
        if handler is None:
            return _failure(request_id, -32601, f"不支持的方法：{method}")
        try:
            return {"jsonrpc": "2.0", "id": request_id, "result": handler(params)}
        except ProtocolError as exc:
            code = int((exc.details or {}).get("code", -32603))
            return _failure(request_id, code, exc.message, exc.details)
        except Exception as exc:  # pragma: no cover - 兜底
            return _failure(request_id, -32603, str(exc))

    # ------------------------------------------------------------------
    def handle_http(
        self, method: str, path: str, body: bytes = b""
    ) -> Tuple[int, Dict[str, str], bytes]:
        method = method.upper()
        clean = path.split("?", 1)[0]
        if method == "GET" and clean in CARD_PATHS:
            return 200, {"Content-Type": "application/json; charset=utf-8"}, self._card.to_json().encode("utf-8")
        if method == "GET" and clean in ("/health", "/healthz"):
            return 200, {"Content-Type": "application/json"}, b'{"status":"ok"}'
        if method == "POST" and clean in ("/", "/rpc", "/a2a"):
            try:
                payload = json.loads(body.decode("utf-8") or "{}")
            except ValueError:
                return 400, {"Content-Type": "application/json"}, b'{"error":"invalid json"}'
            response = self.handle(payload if isinstance(payload, dict) else {})
            return 200, {"Content-Type": "application/json; charset=utf-8"}, json.dumps(
                response, ensure_ascii=False
            ).encode("utf-8")
        return 404, {"Content-Type": "application/json"}, b'{"error":"not found"}'

    def make_handler(self):
        server = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _respond(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                status, headers, payload = server.handle_http(method, self.path, body)
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):  # noqa: N802
                self._respond("GET")

            def do_POST(self):  # noqa: N802
                self._respond("POST")

            def log_message(self, *args):  # 静默
                pass

        return _Handler

    def serve(self, host: str = "127.0.0.1", port: int = 0, *, background: bool = True):
        httpd = ThreadingHTTPServer((host, port), self.make_handler())
        if not background:
            return httpd
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        return httpd


# ----------------------------------------------------------------------
def _parts_to_text(parts: Any) -> str:
    if not isinstance(parts, list):
        return ""
    chunks = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        kind = part.get("kind") or part.get("type")
        if kind == "text":
            chunks.append(str(part.get("text", "")))
        elif kind in ("file", "data"):
            chunks.append(f"[{kind}]")
    return "\n".join(chunk for chunk in chunks if chunk)


def _failure(request_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": code, "message": message or _ERRORS.get(code, "错误")}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _iso(moment: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(moment))


__all__ = ["A2AServer", "Runner"]
