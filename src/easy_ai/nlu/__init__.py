"""理解层：输入归一化与统一话语对象。

P0 只提供最小可用的 ``normalize`` 与 ``Utterance``；
intent / slots / rewrite 在 P2 之后逐步接入现有实现。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List

_WHITESPACE = re.compile(r"[ \t\u3000]+")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    """全半角统一、去控制字符、压缩空白；保留换行。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub("", text)
    lines = [_WHITESPACE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


@dataclass
class Utterance:
    text: str
    normalized: str = ""
    lang: str = "unknown"
    intent: str = "unknown"
    confidence: float = 0.0
    slots: Dict[str, Any] = field(default_factory=dict)
    keywords: List[str] = field(default_factory=list)
    embedding: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.normalized:
            self.normalized = normalize(self.text)


def detect_language(text: str) -> str:
    """极简语言判断：只区分中文 / 拉丁 / 其他，够路由用。"""
    if not text:
        return "unknown"
    han = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    if han and han >= latin:
        return "zh"
    if latin:
        return "en"
    return "unknown"


def annotate(text: str) -> Utterance:
    utterance = Utterance(text=text)
    utterance.lang = detect_language(utterance.normalized)
    return utterance


__all__ = ["Utterance", "annotate", "detect_language", "normalize"]
