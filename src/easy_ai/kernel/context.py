"""服务容器：注册表集合 + 实例缓存 + 默认解析 + 事件出口。"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .config import Config
from .errors import ContractError
from .events import EventBus
from .registry import Registry

_log = logging.getLogger(__name__)


class Context:
    """组件之间唯一的依赖入口。

    ``resolve`` 找不到时返回 ``None``（调用方可用 ``Null*`` 兜底），
    ``require`` 找不到时抛 ``ContractError``。
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        events: Optional[EventBus] = None,
        tracer: Any = None,
    ) -> None:
        self.config = config or Config.load()
        self.events = events or EventBus()
        self.tracer = tracer
        self.registries: Dict[str, Registry] = {}
        self._instances: Dict[tuple, Any] = {}

    # ------------------------------------------------------------------
    # 注册
    # ------------------------------------------------------------------
    def registry(self, kind: str) -> Registry:
        return self.registries.setdefault(kind, Registry(kind))

    def register(
        self,
        kind: str,
        name: str,
        factory: Any,
        *,
        replace: bool = False,
        priority: int = 50,
        meta: Optional[dict] = None,
    ) -> None:
        if not callable(factory):
            instance = factory
            factory = lambda _cfg=None, _instance=instance: _instance  # noqa: E731
        self.registry(kind).register(
            name, factory, replace=replace, priority=priority, meta=meta
        )
        self._instances.pop((kind, name), None)

    def unregister(self, kind: str, name: str) -> bool:
        self._instances.pop((kind, name), None)
        registry = self.registries.get(kind)
        return registry.unregister(name) if registry else False

    # ------------------------------------------------------------------
    # 解析
    # ------------------------------------------------------------------
    def _default_name(self, kind: str) -> Optional[str]:
        if kind == "models":
            configured = self.config.get("models.default")
            registry = self.registries.get(kind)
            if configured and registry and registry.has(configured):
                return configured
        registry = self.registries.get(kind)
        if not registry:
            return None
        names = registry.names()
        return names[0] if names else None

    def resolve(self, kind: str, name: Optional[str] = None, cfg: Optional[dict] = None) -> Any:
        registry = self.registries.get(kind)
        if not registry:
            return None
        target = name or self._default_name(kind)
        if not target:
            return None
        key = (kind, target)
        if key in self._instances and cfg is None:
            return self._instances[key]
        if not registry.has(target):
            return None
        instance = registry.create(target, cfg)
        if cfg is None:
            self._instances[key] = instance
        return instance

    def require(self, kind: str, name: Optional[str] = None, cfg: Optional[dict] = None) -> Any:
        instance = self.resolve(kind, name, cfg)
        if instance is None:
            available = ", ".join(self.registries[kind].names()) if kind in self.registries else "无"
            raise ContractError(
                f"缺少必需组件：{kind}/{name or '(默认)'}；可用：{available}"
            )
        return instance

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------
    def emit(self, topic: str, payload: Optional[dict] = None, *, critical: bool = False) -> int:
        return self.events.emit(topic, payload, critical=critical)

    def close(self) -> None:
        self.events.close()
        self._instances.clear()

    def info(self) -> Dict[str, Any]:
        return {
            "config": repr(self.config),
            "registries": {
                kind: registry.names() for kind, registry in self.registries.items()
            },
            "instances": [f"{kind}:{name}" for kind, name in self._instances],
        }

    def __repr__(self) -> str:
        return f"<Context registries={list(self.registries)}>"
