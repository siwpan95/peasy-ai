"""策略 DSL：用数据描述「什么情况下拒绝/要求审批」，而不是散落在 if 里。

规则是纯数据（JSON 可存、可 review），匹配器只做显式比较：
``tool``（fnmatch）、``risk``、``min_risk``、``source``、``text_contains``、``tags``。
所有条件 AND；任一条命中即返回该条的动作，**先命中先生效**（顺序即优先级）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from . import GuardDecision

# 风险序与 actions.types.RISK_ORDER 必须一致；tests/test_guardrails.py 里有断言守着，
# 这里本地定义是为了让 guardrails 不依赖 actions 包（少一层导入耦合）。
RISK_ORDER = {"read": 0, "write": 1, "exec": 2, "net": 3, "pay": 4}


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


@dataclass(frozen=True)
class PolicyRule:
    id: str
    when: Dict[str, Any] = field(default_factory=dict)
    action: str = "deny"  # deny / ask / allow
    reason: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PolicyRule":
        rule_id = str(data.get("id") or "").strip()
        if not rule_id:
            raise ValueError("策略规则缺少 id")
        action = str(data.get("action") or "deny")
        if action not in ("deny", "ask", "allow"):
            raise ValueError(f"策略规则 {rule_id} 的 action 非法：{action}")
        when = data.get("when") or {}
        if not isinstance(when, Mapping):
            raise ValueError(f"策略规则 {rule_id} 的 when 必须是对象")
        return cls(rule_id, dict(when), action, str(data.get("reason") or ""))

    # ------------------------------------------------------------------
    def matches(self, subject: Mapping[str, Any]) -> bool:
        when = self.when
        if "tool" in when:
            patterns = _as_list(when["tool"])
            if not any(fnmatch(str(subject.get("tool") or ""), pattern) for pattern in patterns):
                return False
        if "risk" in when:
            if str(subject.get("risk") or "") not in _as_list(when["risk"]):
                return False
        if "min_risk" in when:
            floor = RISK_ORDER.get(str(when["min_risk"]), 0)
            actual = RISK_ORDER.get(str(subject.get("risk") or ""), len(RISK_ORDER))
            if actual < floor:
                return False
        if "source" in when:
            if str(subject.get("source") or "") not in _as_list(when["source"]):
                return False
        if "text_contains" in when:
            text = str(subject.get("text") or "")
            needles = _as_list(when["text_contains"])
            if not any(needle and needle in text for needle in needles):
                return False
        if "tags" in when:
            wanted = set(_as_list(when["tags"]))
            actual_tags = set(_as_list(subject.get("tags")))
            if not (wanted & actual_tags):
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "when": dict(self.when), "action": self.action, "reason": self.reason}


class PolicyEngine:
    name = "policy"

    def __init__(self, rules: Optional[Sequence[Any]] = None) -> None:
        self.rules: List[PolicyRule] = []
        for item in rules or []:
            self.rules.append(item if isinstance(item, PolicyRule) else PolicyRule.from_dict(item))

    @classmethod
    def from_config(cls, config: Any) -> "PolicyEngine":
        raw = config.get("guardrails.policy.rules", []) if config is not None else []
        return cls(raw if isinstance(raw, list) else [])

    # ------------------------------------------------------------------
    def check(self, subject: Mapping[str, Any]) -> GuardDecision:
        payload = dict(subject or {})
        for rule in self.rules:
            if rule.matches(payload):
                return GuardDecision(
                    action=rule.action,
                    reason=rule.reason or f"命中策略 {rule.id}",
                    details={"rule": rule.id, "when": dict(rule.when)},
                )
        return GuardDecision(action="allow", details={"rules": len(self.rules)})

    def evaluate(self, **subject: Any) -> GuardDecision:
        return self.check(subject)

    def describe(self) -> List[Dict[str, Any]]:
        return [rule.to_dict() for rule in self.rules]


__all__ = ["PolicyEngine", "PolicyRule"]
