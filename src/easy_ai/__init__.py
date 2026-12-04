"""
easy-ai：通用 AI 对话框架
===========================

零硬编码、配置驱动、可嵌入任意项目的 AI 运行时。

发行名 peasy-ai（``pip install peasy-ai``）；导入名 easy_ai（``import easy_ai``）。

2.0 起按 12 层架构组织：kernel / models / nlu / knowledge / memory / reasoning /
actions / orchestration / guardrails / evaluation / telemetry / interfaces + packs。
所有新能力默认关闭，骨架先立；旧 API（AICore / create / ResponsePipeline /
engine / trpg）保持可用。

包根使用惰性导入：``import easy_ai`` 只加载版本常量，不拖入 AI 栈。
"""

import importlib
from typing import Any

from ._version import API_VERSION, VERSION

__version__ = VERSION
__api_version__ = API_VERSION

# 旧 API（惰性加载，保持向后兼容）
_LAZY = {
    "AICore": ("easy_ai.ai.core", "AICore"),
    "ConfigLoader": ("easy_ai.ai.config_loader", "ConfigLoader"),
    "MemoryStore": ("easy_ai.ai.memory", "MemoryStore"),
    "ResponsePipeline": ("easy_ai.ai.pipeline", "ResponsePipeline"),
    "PipelineResult": ("easy_ai.ai.pipeline", "PipelineResult"),
    "SessionManager": ("easy_ai.ai.session", "SessionManager"),
    "IntentClassifier": ("easy_ai.ai.intent", "IntentClassifier"),
    "create": ("easy_ai.ai.core", "create"),
    "from_dict": ("easy_ai.ai.core", "from_dict"),
    # 2.0 门面
    "Runtime": ("easy_ai.kernel.runtime", "Runtime"),
}

__all__ = [
    "AICore",
    "ConfigLoader",
    "IntentClassifier",
    "MemoryStore",
    "PipelineResult",
    "ResponsePipeline",
    "Runtime",
    "SessionManager",
    "__api_version__",
    "__version__",
    "create",
    "from_dict",
]


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'easy_ai' has no attribute {name!r}")
    module = importlib.import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
