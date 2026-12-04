"""桥接：同一套 `peasy.quality.v1` 方法，换 transport 不改业务代码。

为什么默认 stdio 而不是 HTTP：不占端口、不需要鉴权与进程管理、用完即走；
只有跨机器或需要多客户端时才值得上 HTTP（那属于 P7 接口层）。

错误映射很关键：桥接端把 ``QualityError.code`` 放进 ``error.data.code``，
客户端再按 code 还原成 ``NoModelError`` 等**同一个异常类型**——
所以「进程内」与「跨进程」的调用方可以共用同一段 except。
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from typing import Any, Dict, Mapping, Optional, Sequence

from ..kernel.errors import FeatureDisabled, PeasyError, ProtocolError
from .contract import (
    CONTRACT,
    NoModelError,
    QualityError,
    normalize_method,
    validate_request,
    validate_response,
)

_JSONRPC = "2.0"
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602
_INVALID_REQUEST = -32600
_INTERNAL = -32603
_APP_ERROR = -32000

_CODE_MAP = {
    "QUALITY_NO_MODEL": NoModelError,
    "QUALITY_TOKENIZER": QualityError,
    "QUALITY_ERROR": QualityError,
    "FEATURE_DISABLED": FeatureDisabled,
}


class BridgeError(ProtocolError):
    """桥接协议层错误（错误码来自 JSON-RPC）。"""

    code = "BRIDGE_ERROR"
    http_status = 502


class BridgeServer:
    def __init__(self, service: Any) -> None:
        self.service = service

    # ------------------------------------------------------------------
    def dispatch(self, method: str, params: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        name = normalize_method(method)
        payload = dict(params or {})
        errors = validate_request(name, payload)
        if errors:
            raise QualityError("；".join(errors), details={"errors": errors})
        handler = getattr(self.service, name.replace(".", "_"), None)
        if handler is None:
            raise QualityError(f"服务未实现方法：{name}", details={"method": name})
        try:
            result = handler(**payload)
        except TypeError as exc:  # 参数名写错要暴露，而不是静默忽略
            raise QualityError(f"{name} 调用参数不匹配：{exc}", details={"method": name}) from exc
        problems = validate_response(name, result)
        if problems:  # 服务实现与契约漂移，属于我们的 bug
            raise QualityError("；".join(problems), details={"method": name, "problems": problems})
        return result

    def handle(self, message: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(message, Mapping) or message.get("jsonrpc") != _JSONRPC:
            return _error(message.get("id") if isinstance(message, Mapping) else None,
                          _INVALID_REQUEST, "不符合 JSON-RPC 2.0")
        request_id = message.get("id")
        method = str(message.get("method") or "")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return _error(request_id, _INVALID_PARAMS, "params 必须是对象")
        if "id" not in message:  # 通知：不回复
            return None
        try:
            return {"jsonrpc": _JSONRPC, "id": request_id, "result": self.dispatch(method, params)}
        except PeasyError as exc:
            return _error(request_id, _APP_ERROR, exc.message,
                          {"code": exc.code, "details": exc.details})
        except Exception as exc:  # pragma: no cover - 兜底
            return _error(request_id, _INTERNAL, str(exc))

    # ------------------------------------------------------------------
    def serve_stdio(self, stdin: Any = None, stdout: Any = None, max_requests: int = 0) -> int:
        source = stdin if stdin is not None else sys.stdin
        sink = stdout if stdout is not None else sys.stdout
        handled = 0
        while max_requests <= 0 or handled < max_requests:
            line = source.readline()
            if not line:
                break
            text = line.strip()
            if not text:
                continue
            try:
                message = json.loads(text)
            except ValueError:
                response = _error(None, -32700, "JSON 解析失败")
            else:
                response = self.handle(message if isinstance(message, dict) else {})
            if response is not None:
                sink.write(json.dumps(response, ensure_ascii=False) + "\n")
                sink.flush()
            handled += 1
        return handled


# ----------------------------------------------------------------------
# 传输
# ----------------------------------------------------------------------
class LocalTransport:
    """进程内传输：测试与「先跑通契约，再决定要不要跨进程」的场景。"""

    name = "local"

    def __init__(self, service: Any) -> None:
        self.server = BridgeServer(service)

    def request(self, method: str, params: Mapping[str, Any]) -> Dict[str, Any]:
        return self.server.dispatch(method, params)

    def close(self) -> None:
        return None


class StdioTransport:
    """子进程传输：一行一条 JSON-RPC。"""

    name = "stdio"

    def __init__(
        self,
        command: Optional[Sequence[str]] = None,
        *,
        env: Optional[Mapping[str, str]] = None,
        cwd: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> None:
        if isinstance(command, (str, bytes)):
            raise FlagError("command 必须是参数列表")
        self.command = list(command or [sys.executable, "-m", "easy_ai", "quality", "serve"])
        self.env = dict(env or {})
        self.cwd = cwd
        self.timeout_s = float(timeout_s)
        self._process: Optional[subprocess.Popen] = None
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._ids = 0

    def start(self) -> None:
        if self._process is not None:
            return
        env = dict(os.environ)
        env.update(self.env)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            self._process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.cwd,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except OSError as exc:
            raise BridgeError(f"桥接进程启动失败：{exc}", details={"command": self.command}) from exc
        threading.Thread(target=self._drain, args=(self._process.stdout, self._lines), daemon=True).start()
        threading.Thread(target=self._drain_stderr, args=(self._process.stderr,), daemon=True).start()

    def _drain(self, stream: Any, sink: "queue.Queue") -> None:
        if stream is None:
            return
        for line in stream:
            sink.put(line)
        sink.put(None)

    def _drain_stderr(self, stream: Any) -> None:
        if stream is None:
            return
        for _line in stream:  # 丢弃，但保持管道不阻塞
            pass

    def request(self, method: str, params: Mapping[str, Any]) -> Dict[str, Any]:
        self.start()
        process = self._process
        if process is None or process.stdin is None:
            raise BridgeError("桥接进程未就绪")
        self._ids += 1
        request_id = self._ids
        payload = {"jsonrpc": _JSONRPC, "id": request_id, "method": f"peasy.quality.{normalize_method(method)}",
                   "params": dict(params)}
        try:
            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise BridgeError(f"写入桥接进程失败：{exc}") from exc

        try:
            line = self._lines.get(timeout=self.timeout_s)
        except queue.Empty:
            raise BridgeError(f"桥接请求超时（{method}，{self.timeout_s}s）") from None
        if line is None:
            raise BridgeError(f"桥接进程已退出（{method}）")
        try:
            message = json.loads(line)
        except ValueError as exc:
            raise BridgeError(f"桥接响应不是 JSON：{exc}") from exc
        if message.get("error"):
            error = message["error"]
            data = error.get("data") or {}
            code = str(data.get("code") or "")
            exc_type = _CODE_MAP.get(code, BridgeError)
            raise exc_type(
                str(error.get("message") or "桥接调用失败"),
                details={"code": code, "details": data.get("details") or {}, "method": method},
            )
        return message.get("result") or {}

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:  # pragma: no cover
            pass
        try:
            process.terminate()
            process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            try:
                process.kill()
            except OSError:  # pragma: no cover
                pass


class FlagError(ValueError):
    """参数用法错误（不进入 PeasyError 体系，属于调用方 bug）。"""


# ----------------------------------------------------------------------
class BridgeClient:
    """与 ``QualityService`` 同签名；业务代码换 transport 即可。"""

    def __init__(self, transport: Any, *, contract: str = CONTRACT) -> None:
        self.transport = transport
        self.contract = contract

    def close(self) -> None:
        closer = getattr(self.transport, "close", None)
        if callable(closer):
            closer()

    def __enter__(self) -> "BridgeClient":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _call(self, method: str, **params: Any) -> Dict[str, Any]:
        payload = {key: value for key, value in params.items() if value is not None}
        return self.transport.request(method, payload)

    # ------------------------------------------------------------------
    def manifest(self) -> Dict[str, Any]:
        return self._call("manifest")

    def classify(self, text: str, model: Optional[str] = None) -> Dict[str, Any]:
        return self._call("classify", text=str(text), model=model)

    def route(self, text: str, accept: Optional[float] = None, escalate: Optional[float] = None) -> Dict[str, Any]:
        return self._call("route", text=str(text), accept=accept, escalate=escalate)

    def review(self, rows: Optional[Sequence[Mapping[str, Any]]] = None, path: Optional[str] = None,
               per_item: bool = False) -> Dict[str, Any]:
        return self._call("review", rows=list(rows) if rows is not None else None, path=path,
                          per_item=per_item or None)

    def select(self, archive: str, out: str, min_confidence: float = 0.6) -> Dict[str, Any]:
        return self._call("select", archive=str(archive), out=str(out), min_confidence=min_confidence)

    def train(self, dataset_ref: str, config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        return self._call("train", dataset_ref=str(dataset_ref), config=dict(config or {}))


# ----------------------------------------------------------------------
def _error(request_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": int(code), "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": _JSONRPC, "id": request_id, "error": error}


def open_client(service: Any = None, *, transport: Optional[str] = None, **kwargs: Any) -> BridgeClient:
    """工厂：``transport="local"`` 用进程内，``"stdio"`` 起子进程。"""
    mode = (transport or "local").lower()
    if mode == "local":
        if service is None:
            raise FlagError("local transport 需要传入 service")
        return BridgeClient(LocalTransport(service))
    if mode == "stdio":
        return BridgeClient(StdioTransport(kwargs.get("command"), env=kwargs.get("env"),
                                           cwd=kwargs.get("cwd"), timeout_s=kwargs.get("timeout_s", 30)))
    raise FlagError(f"未知 transport：{mode}（可用 local / stdio）")


__all__ = [
    "BridgeClient",
    "BridgeError",
    "BridgeServer",
    "FlagError",
    "LocalTransport",
    "StdioTransport",
    "open_client",
]
