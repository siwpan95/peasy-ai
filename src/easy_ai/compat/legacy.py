"""旧路径兼容层：别名登记与弃用告警。

P0 只提供机制；P8 迁移 engine/trpg/paotuan 时填充 ``ALIASES``。
"""
from __future__ import annotations

import importlib
import sys
import warnings
from typing import Dict

# 旧模块路径 → 新模块路径（P8 填充）
ALIASES: Dict[str, str] = {}


def deprecated(old: str, new: str, since: str = "2.0") -> None:
    warnings.warn(
        f"{old} 已弃用（since {since}），请改用 {new}",
        DeprecationWarning,
        stacklevel=2,
    )


def install_aliases() -> int:
    """把 ALIASES 中的旧路径指向新模块；返回安装数量。"""
    count = 0
    for old, new in ALIASES.items():
        if old in sys.modules:
            continue
        try:
            sys.modules[old] = importlib.import_module(new)
            count += 1
        except ImportError:
            continue
    return count


__all__ = ["ALIASES", "deprecated", "install_aliases"]
