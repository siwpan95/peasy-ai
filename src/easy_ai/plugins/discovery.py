"""插件发现：entry points 为主，本地目录为辅，allowlist 兜底。

三条边界写死，避免「装个包就能执行任意代码」这种默认：
1. **发现不等于加载**：`discover()` 只读元数据，不 import 任何插件；
2. **加载要显式**：`load(name)` 才 import；未在 allowlist 且未显式 `trust=True` 的插件
   一律拒绝，并给出可操作的提示；
3. **协议是鸭子类型**：插件对象提供 `register(context)` 或 `setup(registry)` 之一即可，
   不强制继承基类——继承会把 Python 版本/内部类写进对方依赖。

entry point 组名：``easy_ai.plugins``（与 PLAN §16.11 对齐）。
"""
from __future__ import annotations

import importlib
import importlib.metadata as metadata
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..kernel.errors import ContractError

GROUP = "easy_ai.plugins"
KINDS = ("provider", "tool", "guard", "pack", "exporter", "other")


@dataclass
class PluginInfo:
    name: str
    value: str = ""
    group: str = GROUP
    dist: str = ""
    version: str = ""
    source: str = "entry_point"  # entry_point / local
    loaded: bool = False
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "group": self.group,
            "dist": self.dist,
            "version": self.version,
            "source": self.source,
            "loaded": self.loaded,
            "error": self.error,
            "metadata": dict(self.metadata),
        }


def _entry_points(group: str) -> List[Any]:
    """兼容 3.9+ / 3.10+ 的入口点 API 差异。"""
    try:
        selected = metadata.entry_points(group=group)
    except TypeError:  # pragma: no cover - 老版本 Python
        selected = metadata.entry_points().get(group, [])  # type: ignore[attr-defined]
    return list(selected)


class PluginRegistry:
    def __init__(
        self,
        context: Any = None,
        *,
        group: str = GROUP,
        allow: Optional[Sequence[str]] = None,
        paths: Optional[Sequence[str]] = None,
        trust: bool = False,
    ) -> None:
        self.context = context
        self.group = group
        self.allow = list(allow or [])
        self.paths = [Path(item).expanduser() for item in (paths or [])]
        self.trust = bool(trust)
        self._infos: Dict[str, PluginInfo] = {}
        self._objects: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    def discover(self) -> List[PluginInfo]:
        """只读元数据：不 import 插件代码。"""
        found: Dict[str, PluginInfo] = {}
        for entry in _entry_points(self.group):
            name = str(getattr(entry, "name", "") or "")
            if not name:
                continue
            dist = getattr(entry, "dist", None)
            found[name] = PluginInfo(
                name=name,
                value=str(getattr(entry, "value", "")),
                dist=str(getattr(dist, "name", "") or ""),
                version=str(getattr(dist, "version", "") or ""),
            )
        for directory in self.paths:
            for path in sorted(directory.glob("*.py")):
                if path.name.startswith("_"):
                    continue
                found.setdefault(
                    path.stem,
                    PluginInfo(name=path.stem, value=str(path), source="local"),
                )
        self._infos.update(found)
        return sorted(found.values(), key=lambda item: item.name)

    # ------------------------------------------------------------------
    def _allowed(self, name: str) -> bool:
        if self.allow:
            return name in self.allow
        return self.trust

    def load(self, name: str, *, trust: Optional[bool] = None) -> Any:
        if name in self._objects:
            return self._objects[name]
        info = self._infos.get(name)
        if info is None:
            self.discover()
            info = self._infos.get(name)
        if info is None:
            # 本地目录按文件名兜底：`plugin load demo` 对应 demo.py，不必先知道目录
            for directory in self.paths:
                candidate = directory / f"{name}.py"
                if candidate.is_file():
                    info = PluginInfo(name=name, value=str(candidate), source="local")
                    self._infos[name] = info
                    break
        if info is None:
            raise ContractError(f"未发现插件：{name}（组 {self.group}）")

        enabled = self.trust if trust is None else bool(trust)
        if not (enabled or self._allowed(name)):
            raise ContractError(
                f"插件 {name} 不在 allowlist，且未显式信任；"
                "把它加入 plugins.allow，或用 --trust 单次放行",
                details={"plugin": name, "allow": self.allow},
            )

        try:
            target = self._import(info)
        except Exception as exc:
            info.error = f"导入失败：{exc}"
            raise ContractError(f"插件 {name} 导入失败：{exc}") from exc

        if hasattr(target, "register"):
            target.register(self.context)
        elif hasattr(target, "setup"):
            target.setup(self)
        elif callable(target):
            target(self.context)
        else:
            raise ContractError(f"插件 {name} 没有 register/setup，也不是可调用对象")

        info.loaded = True
        info.error = ""
        self._objects[name] = target
        return target

    def _import(self, info: PluginInfo) -> Any:
        if info.source == "local":
            path = Path(info.value)
            module_name = f"peasy_plugin_{path.stem}"
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ContractError(f"无法从文件加载插件：{path}")
            module = importlib.util.module_from_spec(spec)
            # 放进 sys.modules：避免重复 exec，也让插件内部的相对导入有锚点
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return getattr(module, "PLUGIN", module)
        module_name, _, attr = info.value.partition(":")
        module = importlib.import_module(module_name)
        return getattr(module, attr) if attr else module

    def load_all(self) -> List[str]:
        loaded: List[str] = []
        for info in self.discover():
            if not (self.trust or self._allowed(info.name)):
                continue
            self.load(info.name)
            loaded.append(info.name)
        return loaded

    # ------------------------------------------------------------------
    def describe(self) -> List[Dict[str, Any]]:
        if not self._infos:
            self.discover()
        return [self._infos[name].to_dict() for name in sorted(self._infos)]

    def get(self, name: str) -> Optional[PluginInfo]:
        return self._infos.get(name)


def registry_from_config(config: Any, context: Any = None, *, trust: bool = False) -> PluginRegistry:
    return PluginRegistry(
        context,
        allow=[str(item) for item in (config.get("plugins.allow", []) or [])],
        paths=[str(item) for item in (config.get("plugins.paths", []) or [])],
        trust=trust or bool(config.get("plugins.discovery", False)),
    )


__all__ = ["GROUP", "KINDS", "PluginInfo", "PluginRegistry", "registry_from_config"]
