"""领域包：清单、加载器，以及 narrative / trpg / quality 三个内置包。

P0 只提供清单结构与加载器骨架；实际迁移在 P8。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..kernel.errors import ConfigError


@dataclass
class PackManifest:
    name: str
    version: str = "0.0.0"
    api: str = "2.0"
    entry: str = ""
    provides: List[str] = field(default_factory=list)
    requires: List[str] = field(default_factory=list)
    assets: List[str] = field(default_factory=list)
    evals: List[str] = field(default_factory=list)
    description: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PackManifest":
        if not isinstance(data, dict) or not data.get("name"):
            raise ConfigError("包清单缺少 name")
        return cls(
            name=str(data["name"]),
            version=str(data.get("version", "0.0.0")),
            api=str(data.get("api", "2.0")),
            entry=str(data.get("entry", "")),
            provides=list(data.get("provides", [])),
            requires=list(data.get("requires", [])),
            assets=list(data.get("assets", [])),
            evals=list(data.get("evals", [])),
            description=str(data.get("description", "")),
        )

    @classmethod
    def load(cls, path: str) -> "PackManifest":
        target = Path(path).expanduser()
        if target.is_dir():
            target = target / "pack.json"
        if not target.is_file():
            raise ConfigError(f"包清单不存在：{target}")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"读取包清单失败：{target}：{exc}") from exc
        return cls.from_dict(payload)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "api": self.api,
            "entry": self.entry,
            "provides": list(self.provides),
            "requires": list(self.requires),
            "assets": list(self.assets),
            "evals": list(self.evals),
            "description": self.description,
        }


class PackLoader:
    """按清单加载领域包；P0 只校验清单，不执行 entry。"""

    def __init__(self, context: Any = None) -> None:
        self.context = context
        self.loaded: List[PackManifest] = []

    def load(self, path: str) -> Optional[PackManifest]:
        manifest = PackManifest.load(path)
        self.loaded.append(manifest)
        return manifest


__all__ = ["PackLoader", "PackManifest"]
