"""可续接的流：把生成结果先落缓冲区，再推给连接。

为什么不是「边生成边写 socket」：客户端一断，同步生成就跟着断，重连只能从头发起。
这里把生成放到独立线程，事件按序号进缓冲；连接只是缓冲区的读者，
断开不影响生成，重连带上 ``Last-Event-ID`` 就能从下一条继续。

缓冲区有 TTL 与容量上限：这东西是给「断线几秒内重连」用的，不是持久日志。
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class Chunk:
    index: int
    data: str

    def sse(self) -> bytes:
        return f"id: {self.index}\ndata: {self.data}\n\n".encode("utf-8")


class _Stream:
    def __init__(self, stream_id: str, kind: str) -> None:
        self.id = stream_id
        self.kind = kind
        self.chunks: List[Chunk] = []
        self.done = False
        self.error = ""
        self.created = time.time()
        self.updated = self.created
        self.condition = threading.Condition()


class StreamStore:
    def __init__(self, *, ttl_s: float = 120.0, max_chunks: int = 4096, max_streams: int = 64) -> None:
        self.ttl_s = float(ttl_s)
        self.max_chunks = int(max_chunks)
        self.max_streams = int(max_streams)
        self._streams: Dict[str, _Stream] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def open(self, kind: str = "chat") -> str:
        stream_id = uuid.uuid4().hex[:16]
        with self._lock:
            self.prune_locked()
            if len(self._streams) >= self.max_streams:
                oldest = min(self._streams.values(), key=lambda item: item.created)
                self._streams.pop(oldest.id, None)
            self._streams[stream_id] = _Stream(stream_id, kind)
        return stream_id

    def append(self, stream_id: str, data: str) -> int:
        with self._lock:
            stream = self._streams.get(stream_id)
            if stream is None:
                raise KeyError(stream_id)
        with stream.condition:
            if len(stream.chunks) >= self.max_chunks:
                stream.done = True
                stream.error = "stream_overflow"
                stream.condition.notify_all()
                return -1
            chunk = Chunk(len(stream.chunks), data)
            stream.chunks.append(chunk)
            stream.updated = time.time()
            stream.condition.notify_all()
            return chunk.index

    def finish(self, stream_id: str, *, error: str = "") -> None:
        with self._lock:
            stream = self._streams.get(stream_id)
        if stream is None:
            return
        with stream.condition:
            stream.done = True
            stream.error = error
            stream.updated = time.time()
            stream.condition.notify_all()

    # ------------------------------------------------------------------
    def read(self, stream_id: str, *, from_index: int = 0, timeout_s: float = 15.0) -> Optional[List[Chunk]]:
        """等待新数据；返回 ``None`` 表示流不存在或等待超时。"""
        with self._lock:
            stream = self._streams.get(stream_id)
        if stream is None:
            return None
        deadline = time.time() + max(0.1, float(timeout_s))
        with stream.condition:
            while True:
                pending = [chunk for chunk in stream.chunks if chunk.index >= max(0, int(from_index))]
                if pending or stream.done:
                    return pending
                remaining = deadline - time.time()
                if remaining <= 0:
                    return []
                stream.condition.wait(timeout=remaining)

    def state(self, stream_id: str) -> Dict[str, object]:
        with self._lock:
            stream = self._streams.get(stream_id)
        if stream is None:
            return {"exists": False}
        return {
            "exists": True,
            "id": stream.id,
            "kind": stream.kind,
            "chunks": len(stream.chunks),
            "done": stream.done,
            "error": stream.error,
            "age_s": round(time.time() - stream.created, 3),
        }

    def prune_locked(self) -> int:
        now = time.time()
        expired = [key for key, stream in self._streams.items() if now - stream.updated > self.ttl_s]
        for key in expired:
            self._streams.pop(key, None)
        return len(expired)

    def prune(self) -> int:
        with self._lock:
            return self.prune_locked()


__all__ = ["Chunk", "StreamStore"]
