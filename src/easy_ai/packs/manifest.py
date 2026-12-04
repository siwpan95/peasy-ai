"""包清单：`peasy.pack/v1`。

清单只描述事实：叫什么、什么版本、哪一类、入口模块、声明哪些能力、依赖什么。
不写「安装命令」「Python 版本范围」这类运行时才能判断的东西——那是包管理器的事。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping

from ..kernel.errors import ContractError

SCHEMA = "peasy.pack/v1"
KINDS = ("quality", "narrative", "trpg", "tool", "other")

_NAME = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
_VERSION = re.compile(r"^\d+\.\d+\.\d+$")
_ENTRY = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*)*$")


@dataclass
class PackManifest:
    name: str
    version: str = "1.0.0"
    kind: str = "other"
    entry: str = ""
    description: str = ""
    capabilities: List[str] = field(default_factory=list)
    requires: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema: str = SCHEMA

    # ------------------------------------------------------------------
    def validate(self) -> List[str]:
        errors: List[str] = []
        if not _NAME.match(str(self.name or "")):
            errors.append(f"name 非法（小写字母开头，2-32 位，可含 - _）：{self.name}")
        if not _VERSION.match(str(self.version or "")):
            errors.append(f"version 必须是 x.y.z：{self.version}")
        if self.kind not in KINDS:
            errors.append(f"kind 必须是 {KINDS} 之一：{self.kind}")
        if self.entry and not _ENTRY.match(str(self.entry)):
            errors.append(f"entry 必须是点分模块路径：{self.entry}")
        if self.schema != SCHEMA:
            errors.append(f"schema 必须是 {SCHEMA}")
        if errors:
            raise ContractError("；".join(errors), details={"pack": self.name})
        return errors

    # P0 字段名的兼容视图（清单格式 1.x 里叫 api / provides / assets / evals）
    @property
    def api(self) -> str:
        return str(self.metadata.get("api") or "2.0")

    @property
    def provides(self) -> List[str]:
        return list(self.capabilities)

    @property
    def assets(self) -> List[str]:
        return [str(item) for item in (self.metadata.get("assets") or [])]

    @property
    def evals(self) -> List[str]:
        return [str(item) for item in (self.metadata.get("evals") or [])]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "name": self.name,
            "version": self.version,
            "kind": self.kind,
            "entry": self.entry,
            "description": self.description,
            "capabilities": list(self.capabilities),
            "requires": list(self.requires),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PackManifest":
        if not isinstance(data, Mapping):
            raise ContractError("包清单必须是对象")
        manifest = cls(
            name=str(data.get("name") or ""),
            version=str(data.get("version") or "1.0.0"),
            kind=str(data.get("kind") or "other"),
            entry=str(data.get("entry") or ""),
            description=str(data.get("description") or ""),
            capabilities=[
                str(item)
                for item in (data.get("capabilities") or data.get("provides") or [])
            ],
            requires=[str(item) for item in (data.get("requires") or [])],
            metadata={
                **dict(data.get("metadata") or {}),
                **({"api": data["api"]} if data.get("api") else {}),
                **({"assets": list(data.get("assets") or [])} if data.get("assets") else {}),
                **({"evals": list(data.get("evals") or [])} if data.get("evals") else {}),
            },
            schema=str(data.get("schema") or SCHEMA),
        )
        manifest.validate()
        return manifest

    @classmethod
    def load(cls, path: str | Path) -> "PackManifest":
        target = Path(path).expanduser()
        if not target.is_file():
            raise ContractError(f"包清单不存在：{target}")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ContractError(f"包清单无法解析：{target}（{exc}）") from exc
        return cls.from_dict(payload)


__all__ = ["KINDS", "PackManifest", "SCHEMA"]
