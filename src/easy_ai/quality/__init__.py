"""质量服务：`peasy.quality.v1` 契约 + 进程内 facade + 可选 stdio 桥接。

用法（进程内，热路径）：

    from easy_ai.quality import QualityService
    quality = QualityService.from_config(config)
    quality.classify("这段文本……")

用法（跨进程，业务代码不变）：

    from easy_ai.quality import open_client
    quality = open_client(transport="stdio")
    quality.classify("这段文本……")

两者方法签名、返回结构、异常类型一致；契约版本独立于包版本，见 ``contract.py``。
"""
from __future__ import annotations

from .bridge import BridgeClient, BridgeError, BridgeServer, LocalTransport, StdioTransport, open_client
from .contract import (
    COMPATIBILITY,
    CONTRACT,
    MANIFEST_SCHEMA,
    METHODS,
    TOKENIZER_SCHEMA,
    MethodSpec,
    NoModelError,
    QualityError,
    TokenizerError,
    contract_dict,
    describe_methods,
    method_names,
    validate_request,
    validate_response,
)
from .facade import DEFAULT_MODEL_DIR, QualityService
from .manifest import ModelManifest
from .tokenizer import CharTokenizer, FileTokenizer, TokenizerSpec, load_tokenizer, sha256_file

__all__ = [
    "BridgeClient",
    "BridgeError",
    "BridgeServer",
    "COMPATIBILITY",
    "CONTRACT",
    "CharTokenizer",
    "DEFAULT_MODEL_DIR",
    "FileTokenizer",
    "LocalTransport",
    "MANIFEST_SCHEMA",
    "METHODS",
    "MethodSpec",
    "ModelManifest",
    "NoModelError",
    "QualityError",
    "QualityService",
    "StdioTransport",
    "TOKENIZER_SCHEMA",
    "TokenizerError",
    "TokenizerSpec",
    "contract_dict",
    "describe_methods",
    "load_tokenizer",
    "method_names",
    "open_client",
    "sha256_file",
    "validate_request",
    "validate_response",
]
