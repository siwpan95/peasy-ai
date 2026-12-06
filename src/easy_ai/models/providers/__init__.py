"""provider 注册表：type → 类；按配置创建实例。"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from .hf_local import HFLocalProvider
from .local_tiny import LocalTinyProvider
from .mock import MockProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider

PROVIDERS: Dict[str, Callable[..., Any]] = {
    "mock": MockProvider,
    "local_tiny": LocalTinyProvider,
    "openai_compat": OpenAICompatProvider,
    "ollama": OllamaProvider,
    "hf_local": HFLocalProvider,
}


def create_provider(type_name: str, config: Optional[dict] = None):
    try:
        factory = PROVIDERS[type_name]
    except KeyError as exc:
        from ...kernel.errors import ContractError

        raise ContractError(
            f"未知 provider 类型：{type_name}；可用：{', '.join(sorted(PROVIDERS))}"
        ) from exc
    return factory(config or {})


__all__ = [
    "HFLocalProvider",
    "LocalTinyProvider",
    "MockProvider",
    "OllamaProvider",
    "OpenAICompatProvider",
    "PROVIDERS",
    "create_provider",
]
