"""兼容层：旧导入路径的别名与弃用告警。"""
from .legacy import ALIASES, deprecated, install_aliases

__all__ = ["ALIASES", "deprecated", "install_aliases"]
