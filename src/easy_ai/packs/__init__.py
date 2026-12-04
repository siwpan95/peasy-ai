"""领域包：清单、加载器，以及 narrative / trpg / quality 三个内置包。

`entry` 指向的模块会被真正 import（等于执行代码），所以 `load_path` 只用于本地
可信清单；`allow` / `deny` 名单是给宿主收紧用的，不是沙箱。
"""
from __future__ import annotations

from .loader import BUILTIN_MANIFESTS, LoadedPack, PackLoader, builtin_loader
from .manifest import KINDS, SCHEMA, PackManifest

__all__ = [
    "BUILTIN_MANIFESTS",
    "KINDS",
    "LoadedPack",
    "PackLoader",
    "PackManifest",
    "SCHEMA",
    "builtin_loader",
]
