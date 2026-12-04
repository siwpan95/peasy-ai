"""组件生命周期：按依赖拓扑启动，失败逆序回滚。"""
from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Dict, Iterable, List

from .errors import ContractError

_log = logging.getLogger(__name__)


class State(str, Enum):
    CREATED = "created"
    CONFIGURED = "configured"
    STARTED = "started"
    STOPPED = "stopped"
    DISPOSED = "disposed"
    FAILED = "failed"


class LifecycleManager:
    """最小可用的组件容器。

    组件只需提供 ``name``、``setup(ctx)``、``dispose()``；
    依赖通过 ``requires``（组件名元组）声明。
    """

    def __init__(self) -> None:
        self._components: Dict[str, Any] = {}
        self._states: Dict[str, State] = {}

    def add(self, component: Any) -> None:
        name = getattr(component, "name", None)
        if not name:
            raise ContractError(f"组件缺少 name：{component!r}")
        if name in self._components:
            raise ContractError(f"组件重复：{name}")
        if not callable(getattr(component, "setup", None)):
            raise ContractError(f"组件缺少 setup()：{name}")
        if not callable(getattr(component, "dispose", None)):
            raise ContractError(f"组件缺少 dispose()：{name}")
        self._components[name] = component
        self._states[name] = State.CREATED

    def order(self) -> List[str]:
        """拓扑排序；依赖缺失或成环抛 ContractError。"""
        visited: Dict[str, int] = {}
        ordered: List[str] = []

        def visit(name: str, trail: List[str]) -> None:
            state = visited.get(name, 0)
            if state == 2:
                return
            if state == 1:
                cycle = " → ".join(trail + [name])
                raise ContractError(f"组件依赖成环：{cycle}")
            if name not in self._components:
                raise ContractError(f"依赖的组件不存在：{name}")
            visited[name] = 1
            requires = getattr(self._components[name], "requires", ()) or ()
            for dependency in requires:
                visit(dependency, trail + [name])
            visited[name] = 2
            ordered.append(name)

        for name in self._components:
            visit(name, [])
        return ordered

    def start(self, ctx: Any) -> "LifecycleManager":
        started: List[str] = []
        for name in self.order():
            component = self._components[name]
            try:
                component.setup(ctx)
                self._states[name] = State.STARTED
                started.append(name)
            except Exception:
                self._states[name] = State.FAILED
                _log.error("组件启动失败：%s", name, exc_info=True)
                self._rollback(started)
                raise
        return self

    def _rollback(self, started: Iterable[str]) -> None:
        for name in reversed(list(started)):
            try:
                self._components[name].dispose()
                self._states[name] = State.DISPOSED
            except Exception as exc:  # pragma: no cover - 回滚异常只记日志
                _log.warning("组件回滚失败 %s：%s", name, exc)

    def stop(self) -> None:
        for name in reversed(self.order()):
            if self._states.get(name) != State.STARTED:
                continue
            try:
                self._components[name].dispose()
                self._states[name] = State.STOPPED
            except Exception as exc:
                self._states[name] = State.FAILED
                _log.warning("组件停止失败 %s：%s", name, exc)

    def state(self, name: str) -> State:
        return self._states.get(name, State.CREATED)

    def states(self) -> Dict[str, str]:
        return {name: state.value for name, state in self._states.items()}

    def __len__(self) -> int:
        return len(self._components)
