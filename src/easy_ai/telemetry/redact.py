"""属性脱敏：键名命中即整值遮盖，值里的密钥形态再做一次正则清洗。

原则：
- **键优先**：``api_key`` / ``authorization`` / ``token`` 这类键，值一律 ``***``，
  不去猜值里有没有敏感信息；
- **值兜底**：剩下的字符串过一遍密钥正则，防止密钥被塞进 ``prompt`` 里；
- **内容开关**：``capture_content=False`` 时，长文本（提示词、模型输出）只留长度，
  不落原文——这是「默认不采集用户内容」的兑现方式。
"""
from __future__ import annotations

import re
from typing import Any, Dict, Mapping

SENSITIVE_KEY = re.compile(
    r"(?i)(api[_-]?key|access[_-]?token|auth(orization)?|cookie|secret|password|passwd|private[_-]?key)"
)
CONTENT_KEY = re.compile(r"(?i)^(prompt|completion|content|messages?|text|input|output|query)$")

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"pypi-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}"),
)


def _scrub(value: str) -> str:
    result = value
    for pattern in _SECRET_PATTERNS:
        result = pattern.sub("***", result)
    return result


def redact_attributes(
    attributes: Mapping[str, Any],
    *,
    capture_content: bool = False,
    max_value_chars: int = 512,
) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        name = str(key)
        if SENSITIVE_KEY.search(name):
            cleaned[name] = "***"
            continue

        if isinstance(value, str):
            if not capture_content and CONTENT_KEY.search(name.split(".")[-1]):
                cleaned[f"{name}.length"] = len(value)
                continue
            text = _scrub(value)
            if max_value_chars and len(text) > max_value_chars:
                text = text[:max_value_chars] + "…"
            cleaned[name] = text
            continue

        if isinstance(value, Mapping):
            cleaned[name] = redact_attributes(
                value, capture_content=capture_content, max_value_chars=max_value_chars
            )
            continue

        if isinstance(value, (list, tuple)):
            cleaned[name] = [
                _scrub(item) if isinstance(item, str) else item for item in value
            ][:50]
            continue

        cleaned[name] = value
    return cleaned


__all__ = ["CONTENT_KEY", "SENSITIVE_KEY", "redact_attributes"]
