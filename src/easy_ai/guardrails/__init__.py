"""安全层：输入 / 输出 / 策略 / 污点 / 审计。

P0 只提供决策结构与默认放行实现；策略 DSL 在 P6 落地。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class GuardDecision:
    action: str = "allow"  # allow / deny / transform / ask
    reason: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    transformed: Any = None

    def __bool__(self) -> bool:
        return self.action == "allow"


class AllowAllGuard:
    name = "allow"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def check(self, payload: Any) -> GuardDecision:
        return GuardDecision(action="allow")


__all__ = ["AllowAllGuard", "GuardDecision"]
