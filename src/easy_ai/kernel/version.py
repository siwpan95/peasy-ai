"""版本单一来源：包版本在代码里定义，发布前与 pyproject 双向核对。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Tuple

from .._version import API_VERSION, VERSION


def get_version() -> str:
    return VERSION


def distribution_version() -> Optional[str]:
    """已安装分发的版本；源码运行时可能为 None。"""
    try:
        from importlib.metadata import version

        return version("peasy-ai")
    except Exception:
        return None


def version_info() -> dict:
    return {
        "version": VERSION,
        "api_version": API_VERSION,
        "distribution": distribution_version(),
    }


def check_pyproject(path: Optional[str] = None) -> Tuple[bool, str]:
    """核对 pyproject 的 version 与代码常量是否一致。"""
    target = Path(path) if path else Path(__file__).resolve().parents[3] / "pyproject.toml"
    if not target.is_file():
        return True, f"未找到 {target}，跳过核对"
    text = target.read_text(encoding="utf-8")
    match = re.search(r'(?m)^\s*version\s*=\s*"([^"]+)"', text)
    if not match:
        return True, "pyproject 未声明 version，跳过核对"
    declared = match.group(1)
    if declared != VERSION:
        return False, f"版本漂移：pyproject={declared} 代码={VERSION}"
    return True, f"版本一致：{VERSION}"
