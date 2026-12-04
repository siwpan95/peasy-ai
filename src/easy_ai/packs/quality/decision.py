"""统一判定：review 与 select 共用一套角色逻辑。"""
from __future__ import annotations

ROLE_ACCEPT = "accept"
ROLE_AUDIT = "audit"
ROLE_NEGATIVE = "negative"


def decide(label: str, confidence: float, threshold: float = 0.6) -> str:
    if label == "good" and confidence >= threshold:
        return ROLE_ACCEPT
    if confidence < threshold:
        return ROLE_AUDIT
    return ROLE_NEGATIVE
