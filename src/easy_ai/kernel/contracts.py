"""核心 Protocol 全集。

这些协议是 12 层能力的「插座」：具体实现由各层提供，内核只认这些方法。
所有协议都用 ``typing.Protocol``，第三方实现不需要继承任何基类。
"""
from __future__ import annotations

from typing import Any, Iterator, Protocol, Sequence, runtime_checkable


@runtime_checkable
class Component(Protocol):
    """有生命周期的可插拔单元。"""

    name: str

    def setup(self, ctx: Any) -> None:
        ...

    def dispose(self) -> None:
        ...


@runtime_checkable
class ModelProvider(Protocol):
    """模型提供方：对话、流式、嵌入、重排。"""

    name: str

    def available(self) -> bool:
        ...

    def capabilities(self) -> Any:
        ...

    def chat(self, req: Any) -> Any:
        ...

    def stream(self, req: Any) -> Iterator[Any]:
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        ...


@runtime_checkable
class Tool(Protocol):
    """可被模型调用的工具。"""

    spec: Any

    def __call__(self, ctx: Any, **kwargs: Any) -> Any:
        ...


@runtime_checkable
class MemoryStore(Protocol):
    """记忆读写。"""

    name: str

    def write(self, item: Any) -> str:
        ...

    def search(self, query: Any) -> list[Any]:
        ...

    def forget(self, selector: Any) -> int:
        ...


@runtime_checkable
class Retriever(Protocol):
    """知识检索。"""

    name: str

    def retrieve(self, query: str, *, top_k: int = 8) -> list[Any]:
        ...


@runtime_checkable
class IndexBackend(Protocol):
    """索引存储后端。"""

    name: str

    def add(self, items: Sequence[Any]) -> int:
        ...

    def search(self, query: str, *, top_k: int = 8) -> list[Any]:
        ...

    def delete(self, ids: Sequence[str]) -> int:
        ...

    def stats(self) -> dict:
        ...


@runtime_checkable
class Guard(Protocol):
    """输入/输出/行动护栏。"""

    name: str

    def check(self, payload: Any) -> Any:
        ...


@runtime_checkable
class Planner(Protocol):
    """推理规划器。"""

    name: str

    def plan(self, state: Any) -> Any:
        ...


@runtime_checkable
class CheckpointStore(Protocol):
    """图执行检查点。"""

    def put(self, thread_id: str, step: int, state: dict) -> str:
        ...

    def get(self, thread_id: str, step: int | None = None) -> dict | None:
        ...

    def list(self, thread_id: str) -> list[int]:
        ...


@runtime_checkable
class TraceExporter(Protocol):
    """span 导出。"""

    name: str

    def export(self, span: Any) -> None:
        ...


@runtime_checkable
class Pack(Protocol):
    """领域包。"""

    manifest: Any

    def register(self, ctx: Any) -> None:
        ...


@runtime_checkable
class Transport(Protocol):
    """MCP / A2A 等协议传输。"""

    name: str

    def connect(self) -> None:
        ...

    def send(self, payload: dict) -> dict:
        ...

    def recv(self) -> dict:
        ...

    def close(self) -> None:
        ...
