"""泛型注册表：名称 → 工厂，支持优先级、替换保护与 entry point 发现。"""
from __future__ import annotations

import inspect
import logging
import threading
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

from .errors import ContractError

T = TypeVar("T")
_log = logging.getLogger(__name__)


class Registry(Generic[T]):
    """线程安全的注册表。

    ``register`` 只登记工厂，不实例化；``create`` 才调用工厂。
    这样可以把「发现」与「构造」分开，缺依赖时只在构造阶段失败。
    """

    def __init__(self, kind: str = "component") -> None:
        self.kind = kind
        self._factories: Dict[str, Callable[..., T]] = {}
        self._meta: Dict[str, dict] = {}
        self._priority: Dict[str, int] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # 注册
    # ------------------------------------------------------------------
    def register(
        self,
        name: str,
        factory: Callable[..., T],
        *,
        replace: bool = False,
        priority: int = 50,
        meta: Optional[dict] = None,
    ) -> None:
        if not name or not callable(factory):
            raise ContractError(f"注册 {self.kind} 需要 name 与可调用工厂")
        with self._lock:
            if name in self._factories and not replace:
                raise ContractError(
                    f"{self.kind} 已注册：{name}（如需覆盖请 replace=True）"
                )
            self._factories[name] = factory
            self._meta[name] = dict(meta or {})
            self._priority[name] = int(priority)

    def unregister(self, name: str) -> bool:
        with self._lock:
            if name not in self._factories:
                return False
            for mapping in (self._factories, self._meta, self._priority):
                mapping.pop(name, None)
            return True

    # ------------------------------------------------------------------
    # 查询 / 构造
    # ------------------------------------------------------------------
    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._factories

    def names(self) -> List[str]:
        """按优先级升序返回名称（同优先级按注册顺序）。"""
        with self._lock:
            return sorted(self._factories, key=lambda n: (self._priority.get(n, 50),))

    def meta(self, name: str) -> dict:
        with self._lock:
            return dict(self._meta.get(name, {}))

    def factory(self, name: str) -> Callable[..., T]:
        with self._lock:
            try:
                return self._factories[name]
            except KeyError as exc:
                raise ContractError(
                    f"未注册的 {self.kind}：{name}；可用：{', '.join(self.names()) or '无'}"
                ) from exc

    def create(self, name: str, cfg: Optional[dict] = None) -> T:
        factory = self.factory(name)
        cfg = dict(cfg or {})
        try:
            signature = inspect.signature(factory)
        except (TypeError, ValueError):
            return factory()  # type: ignore[call-arg]
        required = [
            p
            for p in signature.parameters.values()
            if p.default is inspect.Parameter.empty
            and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if required:
            return factory(cfg)  # type: ignore[call-arg]
        return factory()  # type: ignore[call-arg]

    # ------------------------------------------------------------------
    # entry points
    # ------------------------------------------------------------------
    def discover(self, group: str) -> int:
        """加载 ``group`` 下的 entry points，返回成功注册数量。

        约定：entry point 指向一个可调用对象，签名为 ``register(registry)``
        或 ``register()``；也接受直接指向 ``Registry`` 实例。
        """
        try:
            from importlib.metadata import entry_points
        except ImportError:  # pragma: no cover - Python < 3.8
            return 0

        try:
            selected = entry_points(group=group)
        except TypeError:  # pragma: no cover - 旧版 API
            selected = entry_points().get(group, [])  # type: ignore[attr-defined]

        count = 0
        for entry in selected:
            try:
                loaded = entry.load()
            except Exception as exc:  # pragma: no cover - 依赖缺失
                _log.warning("插件加载失败 %s：%s", entry.name, exc)
                continue
            try:
                if isinstance(loaded, Registry):
                    for name in loaded.names():
                        self.register(name, loaded.factory(name), replace=True)
                        count += 1
                elif callable(loaded):
                    result = loaded(self)
                    count += 1 if result is None else int(bool(result))
                else:
                    _log.warning("插件 %s 不是可调用对象", entry.name)
            except Exception as exc:
                _log.warning("插件注册失败 %s：%s", entry.name, exc)
        return count

    def __len__(self) -> int:
        return len(self._factories)

    def __repr__(self) -> str:
        return f"<Registry {self.kind} n={len(self)} names={self.names()}>"
