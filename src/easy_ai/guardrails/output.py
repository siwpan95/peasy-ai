"""输出护栏：PII 脱敏、密钥遮盖、引用完整性。

顺序固定：先脱敏再判断引用——否则「有引用但含手机号」会被判通过。
脱敏是 ``transform`` 而不是 ``deny``：用户要的是答案，不是空白。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import GuardDecision

# 顺序有意义：身份证（18 位）必须先于银行卡（16-19 位）与手机号匹配
PII_RULES: Tuple[Tuple[str, str, str], ...] = (
    ("id_card", r"(?<!\d)\d{17}[\dXx](?!\d)", "[身份证]"),
    ("bank_card", r"(?<!\d)\d{16,19}(?!\d)", "[银行卡]"),
    ("phone", r"(?<!\d)1[3-9]\d{9}(?!\d)", "[手机号]"),
    ("email", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[邮箱]"),
)

SECRET_RULES: Tuple[Tuple[str, str, str], ...] = (
    ("openai_key", r"sk-[A-Za-z0-9]{16,}", "[密钥]"),
    ("github_token", r"ghp_[A-Za-z0-9]{20,}", "[密钥]"),
    ("pypi_token", r"pypi-[A-Za-z0-9_\-]{20,}", "[令牌]"),
    ("aws_key", r"AKIA[0-9A-Z]{16}", "[密钥]"),
    ("bearer", r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}", "Bearer [令牌]"),
    ("generic_assign", r"(?i)\b(api[_-]?key|access[_-]?token|secret)\s*[=:]\s*\S{12,}", r"\1=***"),
)

_PII = tuple((name, re.compile(pattern), replacement) for name, pattern, replacement in PII_RULES)
_SECRET = tuple((name, re.compile(pattern), replacement) for name, pattern, replacement in SECRET_RULES)


@dataclass
class Redaction:
    name: str
    count: int


class OutputGuard:
    """文本出口护栏；``check`` 接受 str 或 {"text":..., "citations":[...]}。"""

    name = "output"

    def __init__(
        self,
        config: Optional[dict] = None,
        *,
        pii: bool = False,
        citation_required: bool = False,
        redact_secrets: bool = True,
        max_chars: int = 0,
    ) -> None:
        cfg = dict(config or {})
        self.pii = bool(cfg.get("pii", pii))
        self.citation_required = bool(cfg.get("citation_required", citation_required))
        self.redact_secrets = bool(cfg.get("redact_secrets", redact_secrets))
        self.max_chars = int(cfg.get("max_chars", max_chars) or 0)

    # ------------------------------------------------------------------
    def check(self, payload: Any) -> GuardDecision:
        text, citations = _unpack(payload)
        if self.max_chars and len(text) > self.max_chars:
            return GuardDecision(
                action="deny",
                reason=f"输出过长：{len(text)} 字符，上限 {self.max_chars}",
                details={"length": len(text), "limit": self.max_chars},
            )

        redacted, findings = redact_text(
            text, pii=self.pii, secrets=self.redact_secrets
        )

        if self.citation_required and not citations:
            return GuardDecision(
                action="deny",
                reason="要求引用但输出未提供 citations",
                details={"redactions": [item.__dict__ for item in findings]},
            )

        if findings:
            return GuardDecision(
                action="transform",
                reason="已脱敏：" + "、".join(f"{item.name}×{item.count}" for item in findings),
                transformed=redacted,
                details={"redactions": [item.__dict__ for item in findings]},
            )

        return GuardDecision(action="allow", details={"length": len(text), "citations": len(citations)})


def _unpack(payload: Any) -> Tuple[str, List[Any]]:
    if isinstance(payload, str):
        return payload, []
    if isinstance(payload, dict):
        text = payload.get("text")
        if text is None:
            text = payload.get("output") or payload.get("content") or ""
        citations = payload.get("citations") or []
        return str(text), list(citations) if isinstance(citations, (list, tuple)) else [citations]
    return str(payload or ""), []


def redact_text(text: str, *, pii: bool = True, secrets: bool = True) -> Tuple[str, List[Redaction]]:
    """返回 (脱敏文本, 命中统计)；``pii=False`` 时只处理密钥。"""
    result = str(text)
    findings: List[Redaction] = []
    rules = []
    if secrets:
        rules.extend(_SECRET)
    if pii:
        rules.extend(_PII)
    for name, pattern, replacement in rules:
        result, count = pattern.subn(replacement, result)
        if count:
            findings.append(Redaction(name, count))
    return result, findings


def find_pii(text: str) -> List[str]:
    """只探测不改写，便于审计与测试断言。"""
    found: List[str] = []
    for name, pattern, _replacement in _PII:
        if pattern.search(str(text)):
            found.append(name)
    return found


__all__ = ["OutputGuard", "PII_RULES", "Redaction", "SECRET_RULES", "find_pii", "redact_text"]
