"""MCP 传输层：stdio（换行分隔 JSON）与内存双工（测试 / 进程内）。"""
from __future__ import annotations

import collections
import os
import queue
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence

from ...kernel.errors import ProtocolError
from .codec import dump, parse_line

_MAX_STDERR_LINES = 40


class Transport:
    name = "transport"

    def start(self) -> None:  # pragma: no cover - 抽象
        raise NotImplementedError

    def send(self, message: Dict[str, Any]) -> None:  # pragma: no cover
        raise NotImplementedError

    def recv(self, timeout_s: float = 20.0) -> Optional[Dict[str, Any]]:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover
        raise NotImplementedError

    def stderr_tail(self) -> str:
        return ""

    def __enter__(self) -> "Transport":
        self.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


class InMemoryTransport(Transport):
    """把一对队列接成双工，用于进程内跑真实协议逻辑。"""

    name = "memory"

    def __init__(self) -> None:
        self.outgoing: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.incoming: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._started = False
        self._closed = False

    def start(self) -> None:
        self._started = True

    def send(self, message: Dict[str, Any]) -> None:
        if self._closed:
            raise ProtocolError("传输已关闭")
        self.outgoing.put(message)

    def recv(self, timeout_s: float = 20.0) -> Optional[Dict[str, Any]]:
        try:
            return self.incoming.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def push(self, message: Dict[str, Any]) -> None:
        """服务端侧投递响应。"""
        self.incoming.put(message)

    def take(self, timeout_s: float = 0.0) -> Optional[Dict[str, Any]]:
        """服务端侧取出请求。"""
        try:
            return self.outgoing.get(timeout=timeout_s) if timeout_s else self.outgoing.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        self._closed = True

    @classmethod
    def pair(cls) -> "tuple[InMemoryTransport, InMemoryTransport]":
        """返回 (客户端端, 服务端端)：客户端的出口即服务端的入口，反之亦然。"""
        client = cls()
        server = cls()
        client.outgoing = server.incoming
        client.incoming = server.outgoing
        return client, server


class StdioTransport(Transport):
    """启动子进程，按行收发 JSON。"""

    name = "stdio"

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        name: str = "stdio",
    ) -> None:
        if isinstance(command, (str, bytes)):
            raise ProtocolError("command 必须是参数列表，不接受字符串")
        self.command = [str(item) for item in command]
        if not self.command:
            raise ProtocolError("command 不能为空")
        self.env = dict(env or {})
        self.cwd = cwd
        self.name = name
        self._process: Optional[subprocess.Popen] = None
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr: "collections.deque[str]" = collections.deque(maxlen=_MAX_STDERR_LINES)
        self._threads: List[threading.Thread] = []

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._process is not None:
            return
        env = dict(os.environ)
        env.update(self.env)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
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
            raise ProtocolError(f"MCP 服务端启动失败：{exc}", details={"command": self.command}) from exc

        reader = threading.Thread(target=self._read_stdout, name="mcp-stdout", daemon=True)
        errors = threading.Thread(target=self._read_stderr, name="mcp-stderr", daemon=True)
        reader.start()
        errors.start()
        self._threads = [reader, errors]

    def _read_stdout(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _read_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        for line in process.stderr:
            text = line.rstrip("\n")
            if text:
                self._stderr.append(text)

    # ------------------------------------------------------------------
    def send(self, message: Dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise ProtocolError("传输尚未启动")
        if process.poll() is not None:
            raise ProtocolError(f"MCP 服务端已退出（code={process.returncode}）", details={"stderr": self.stderr_tail()})
        try:
            process.stdin.write(dump(message) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise ProtocolError(f"写入 MCP 服务端失败：{exc}", details={"stderr": self.stderr_tail()}) from exc

    def recv(self, timeout_s: float = 20.0) -> Optional[Dict[str, Any]]:
        try:
            line = self._lines.get(timeout=timeout_s)
        except queue.Empty:
            return None
        if line is None:
            return None
        try:
            return parse_line(line)
        except Exception as exc:
            raise ProtocolError(
                f"MCP 服务端返回了无法解析的消息：{exc}",
                details={"line": line[:200], "stderr": self.stderr_tail()},
            ) from exc

    def wait(self, timeout_s: float = 2.0) -> int:
        process = self._process
        if process is None:
            return -1
        try:
            return process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return -1

    def close(self) -> None:
        process = self._process
        self._process = None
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

    def stderr_tail(self) -> str:
        return " | ".join(list(self._stderr)[-5:])


def python_stdio_command(module: str = "easy_ai") -> List[str]:
    return [sys.executable, "-m", module]


class StdioStreamTransport(Transport):
    """服务端模式：直接用当前进程的 stdin/stdout，不起子进程。

    ``recv`` 是阻塞读；``timeout_s`` 被忽略（改为 EOF 结束），
    因为服务端生命周期由父进程关闭管道来结束。
    """

    name = "stdio-stream"

    def __init__(self, stdin: Any = None, stdout: Any = None) -> None:
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stdout = stdout if stdout is not None else sys.stdout
        self._closed = False

    def start(self) -> None:
        return None

    def send(self, message: Dict[str, Any]) -> None:
        if self._closed:
            raise ProtocolError("传输已关闭")
        self._stdout.write(dump(message) + "\n")
        self._stdout.flush()

    def recv(self, timeout_s: float = 20.0) -> Optional[Dict[str, Any]]:
        line = self._stdin.readline()
        if not line:
            return None
        return parse_line(line)

    def close(self) -> None:
        self._closed = True


__all__ = [
    "InMemoryTransport",
    "StdioStreamTransport",
    "StdioTransport",
    "Transport",
    "python_stdio_command",
]
