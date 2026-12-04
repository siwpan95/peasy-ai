"""插件：按 entry points 发现，按 allowlist 加载。

与 `packs` 的区别：pack 是核心自带的领域能力，plugin 是第三方扩展；
两者都要求「先声明、后加载」，都不允许 import 的副作用替你做决定。
"""
from __future__ import annotations

from .discovery import GROUP, KINDS, PluginInfo, PluginRegistry, registry_from_config

__all__ = ["GROUP", "KINDS", "PluginInfo", "PluginRegistry", "registry_from_config"]
