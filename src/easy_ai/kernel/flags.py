"""特性开关与能力探测：默认全关，缺依赖时明确报告缺什么。"""
from __future__ import annotations

import importlib.util
from typing import Dict, List

from .errors import FeatureDisabled

# 能力 → 需要的可选依赖（标准库能力为空）
CAPABILITY_DEPS: Dict[str, List[str]] = {
    "llm": [],
    "rag": ["numpy"],
    "tools": [],
    "mcp": [],
    "a2a": [],
    "graph": [],
    "multiagent": [],
    "episodic_memory": [],
    "semantic_memory": [],
    "guard_model": [],
    "pii_redaction": [],
    "telemetry": [],
    "server": [],
    "web_ui": [],
    "plugin_discovery": [],
}


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class FeatureFlags:
    """读 ``config.features``，提供 enabled / require / capabilities。"""

    def __init__(self, config) -> None:
        self.config = config
        raw = config.get("features", {}) if hasattr(config, "get") else {}
        self._features = dict(raw) if isinstance(raw, dict) else {}

    def enabled(self, name: str, default: bool = False) -> bool:
        return bool(self._features.get(name, default))

    def require(self, name: str) -> None:
        if not self.enabled(name):
            raise FeatureDisabled(
                f"能力未启用：{name}；在 features.{name} 设为 true 后重试",
                details={"feature": name},
            )

    def all(self) -> Dict[str, bool]:
        return dict(self._features)

    def capabilities(self) -> Dict[str, dict]:
        report: Dict[str, dict] = {}
        for name, deps in CAPABILITY_DEPS.items():
            missing = [dep for dep in deps if not _has_module(dep)]
            report[name] = {
                "enabled": self.enabled(name),
                "available": not missing,
                "missing": missing,
            }
        return report

    def describe(self) -> str:
        rows = []
        for name, info in self.capabilities().items():
            state = "on" if info["enabled"] else "off"
            missing = f" 缺 {','.join(info['missing'])}" if info["missing"] else ""
            rows.append(f"{name}={state}{missing}")
        return "; ".join(rows)

    def __repr__(self) -> str:
        return f"<FeatureFlags {self.describe()}>"
