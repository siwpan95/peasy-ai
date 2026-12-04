"""包加载器：登记、导入入口模块、调用 ``setup``。

安全边界写在明面上：``entry`` 会被真正 import，等于执行代码。
所以 ``load_path`` 只应对**本地可信**清单使用；额外提供 ``allow`` / ``deny``
名单，便于宿主限制可加载的包名。这不是沙箱，也不假装是。
"""
from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..kernel.errors import ContractError
from .manifest import PackManifest

BUILTIN_MANIFESTS: List[Dict[str, Any]] = [
    {
        "name": "quality",
        "version": "1.0.0",
        "kind": "quality",
        "entry": "easy_ai.packs.quality",
        "description": "文本质量判定：规则门 + 分类器 + 温度校准",
        "capabilities": ["classify", "route", "review"],
    },
    {
        "name": "narrative",
        "version": "1.0.0",
        "kind": "narrative",
        "entry": "easy_ai.packs.narrative",
        "description": "叙事引擎：事件调度、条件求值、场景推进",
        "capabilities": ["start", "choose", "state"],
    },
    {
        "name": "trpg",
        "version": "1.0.0",
        "kind": "trpg",
        "entry": "easy_ai.packs.trpg",
        "description": "TRPG 工具箱与「迷失之镜」跑团子应用",
        "capabilities": ["dice", "npc", "quest", "loot"],
    },
]


@dataclass
class LoadedPack:
    manifest: PackManifest
    module: Any = None
    loaded_at: float = field(default_factory=time.time)
    setup_error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.manifest.name,
            "version": self.manifest.version,
            "kind": self.manifest.kind,
            "entry": self.manifest.entry,
            "capabilities": list(self.manifest.capabilities),
            "loaded": self.module is not None,
            "setup_error": self.setup_error,
        }


class PackLoader:
    def __init__(
        self,
        context: Any = None,
        *,
        allow: Optional[Sequence[str]] = None,
        deny: Optional[Sequence[str]] = None,
    ) -> None:
        self.context = context
        self.allow = list(allow or [])
        self.deny = list(deny or [])
        self._manifests: Dict[str, PackManifest] = {}
        self._loaded: Dict[str, LoadedPack] = {}

    # ------------------------------------------------------------------
    def register(self, manifest: PackManifest | Mapping[str, Any]) -> PackManifest:
        item = manifest if isinstance(manifest, PackManifest) else PackManifest.from_dict(manifest)
        item.validate()
        if self.deny and item.name in self.deny:
            raise ContractError(f"包被列入 deny：{item.name}")
        if self.allow and item.name not in self.allow:
            raise ContractError(f"包不在 allow 名单：{item.name}")
        existing = self._manifests.get(item.name)
        if existing is not None and existing.version != item.version:
            raise ContractError(f"包 {item.name} 版本冲突：{existing.version} vs {item.version}")
        self._manifests[item.name] = item
        return item

    def register_builtin(self) -> List[str]:
        names = []
        for payload in BUILTIN_MANIFESTS:
            self.register(payload)
            names.append(payload["name"])
        return names

    # ------------------------------------------------------------------
    def load(self, target: str | Path) -> LoadedPack:
        """``target`` 可以是已登记的包名，也可以是清单文件/目录。"""
        path = Path(str(target)).expanduser()
        if path.is_file() or path.is_dir():
            return self.load_path(path)
        manifest = self._manifests.get(str(target))
        if manifest is None:
            raise ContractError(f"未登记的包：{target}；先 register 或传清单路径")
        return self._import(manifest)

    def load_path(self, target: str | Path) -> LoadedPack:
        path = Path(str(target)).expanduser()
        if path.is_dir():
            path = path / "pack.json"
        manifest = PackManifest.load(path)
        self.register(manifest)
        return self._import(manifest)

    def load_all(self) -> List[LoadedPack]:
        if not self._manifests:
            self.register_builtin()
        return [self._import(manifest) for manifest in self._manifests.values() if manifest.entry]

    # ------------------------------------------------------------------
    def _import(self, manifest: PackManifest) -> LoadedPack:
        cached = self._loaded.get(manifest.name)
        if cached is not None and cached.module is not None:
            return cached
        if not manifest.entry:
            loaded = LoadedPack(manifest=manifest, setup_error="entry 为空，仅登记")
            self._loaded[manifest.name] = loaded
            return loaded
        try:
            module = importlib.import_module(manifest.entry)
        except Exception as exc:  # 导入失败要记下来，而不是让整个进程挂掉
            loaded = LoadedPack(manifest=manifest, setup_error=f"导入失败：{exc}")
            self._loaded[manifest.name] = loaded
            return loaded

        loaded = LoadedPack(manifest=manifest, module=module)
        setup = getattr(module, "setup", None)
        if callable(setup):
            try:
                setup(self)
            except Exception as exc:
                loaded.setup_error = f"setup 失败：{exc}"
        self._loaded[manifest.name] = loaded
        if self.context is not None:
            try:
                self.context.register("packs", manifest.name, lambda cfg=None, m=module: m)
            except Exception:
                pass
        return loaded

    # ------------------------------------------------------------------
    def describe(self) -> List[Dict[str, Any]]:
        rows = []
        for name, manifest in self._manifests.items():
            loaded = self._loaded.get(name)
            rows.append(
                {
                    "name": name,
                    "version": manifest.version,
                    "kind": manifest.kind,
                    "capabilities": list(manifest.capabilities),
                    "loaded": bool(loaded and loaded.module),
                    "setup_error": loaded.setup_error if loaded else "",
                }
            )
        return sorted(rows, key=lambda row: row["name"])

    def get(self, name: str) -> Optional[PackManifest]:
        return self._manifests.get(name)


def builtin_loader(context: Any = None) -> PackLoader:
    loader = PackLoader(context)
    loader.register_builtin()
    return loader


__all__ = ["BUILTIN_MANIFESTS", "LoadedPack", "PackLoader", "builtin_loader"]
