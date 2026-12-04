"""安全层：输入 / 输出 / 策略 / 污点 / 审计。

默认放行（``AllowAllGuard``），只有显式配置的规则才拦截 —— 与 1.x 行为一致。
组合入口是 ``GuardChain``：它把四个护栏按固定顺序串起来，顺序写死，避免调用方
自己拼错（例如先查引用再脱敏，就会放过「有引用但含手机号」的输出）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from ..kernel.errors import PolicyDenied


@dataclass
class GuardDecision:
    action: str = "allow"  # allow / deny / transform / ask
    reason: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    transformed: Any = None

    def __bool__(self) -> bool:
        return self.action == "allow"

    def to_dict(self) -> Dict[str, Any]:
        payload = {"action": self.action, "reason": self.reason, "details": dict(self.details)}
        if self.transformed is not None:
            payload["transformed"] = self.transformed
        return payload


class AllowAllGuard:
    name = "allow"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def check(self, payload: Any) -> GuardDecision:
        return GuardDecision(action="allow")


from .audit import AuditLog  # noqa: E402
from .input import InputGuard, detect_injection  # noqa: E402
from .output import OutputGuard, find_pii, redact_text  # noqa: E402
from .policy import PolicyEngine, PolicyRule  # noqa: E402
from .taint import TaintTracker  # noqa: E402


class GuardChain:
    """固定顺序：输入 → 策略/污点（动作）→ 输出。"""

    def __init__(
        self,
        *,
        input_guard: Optional[InputGuard] = None,
        output_guard: Optional[OutputGuard] = None,
        policy: Optional[PolicyEngine] = None,
        taint: Optional[TaintTracker] = None,
        audit: Optional[AuditLog] = None,
    ) -> None:
        self.input_guard = input_guard or InputGuard()
        self.output_guard = output_guard or OutputGuard()
        self.policy = policy or PolicyEngine()
        self.taint = taint or TaintTracker()
        self.audit = audit

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: Any) -> "GuardChain":
        audit_path = config.get("guardrails.audit.path", ".peasy/audit.jsonl")
        return cls(
            input_guard=InputGuard(config.get("guardrails.input", {}) or {}),
            output_guard=OutputGuard(config.get("guardrails.output", {}) or {}),
            policy=PolicyEngine.from_config(config),
            audit=AuditLog(audit_path, enabled=bool(config.get("guardrails.audit.enabled", False))),
        )

    # ------------------------------------------------------------------
    def check_input(self, text: str, *, source: str = "user") -> GuardDecision:
        decision = self.input_guard.check({"text": text, "source": source})
        self._log("guard.input", decision, {"source": source, "length": len(str(text))})
        return decision

    def check_output(self, text: str, *, citations: Optional[list] = None) -> GuardDecision:
        decision = self.output_guard.check({"text": text, "citations": citations or []})
        self._log("guard.output", decision, {"citations": len(citations or [])})
        return decision

    def check_action(self, subject: Dict[str, Any]) -> GuardDecision:
        """行动前检查：先策略，再污点。``sources`` 用于污点溯源。"""
        payload = dict(subject or {})
        decision = self.policy.check(payload)
        if decision.action == "deny":
            self._log("guard.action", decision, {"tool": payload.get("tool"), "risk": payload.get("risk")})
            return decision

        sources = payload.get("sources") or []
        if sources:
            flow = self.taint.check_flow(list(sources), str(payload.get("risk") or ""))
            if flow.action == "deny":
                self._log("guard.taint", flow, {"tool": payload.get("tool"), "sources": len(sources)})
                return flow

        self._log("guard.action", decision, {"tool": payload.get("tool"), "risk": payload.get("risk")})
        return decision

    def check(self, payload: Any) -> GuardDecision:
        """兼容 ``Guard`` 协议：dict 里的 tool/risk 走动作检查，其余按输入文本处理。"""
        if isinstance(payload, dict) and ("tool" in payload or "risk" in payload):
            return self.check_action(payload)
        return self.check_input(str(payload or ""))

    # ------------------------------------------------------------------
    def require(self, decision: GuardDecision) -> GuardDecision:
        """把 deny 变成异常，便于在工具执行链里直接 raise。"""
        if decision.action == "deny":
            raise PolicyDenied(decision.reason or "护栏拒绝", details=decision.details)
        return decision

    def _log(self, event: str, decision: GuardDecision, extra: Dict[str, Any]) -> None:
        if self.audit is None:
            return
        self.audit.append(
            event,
            action=decision.action,
            reason=decision.reason,
            **{key: value for key, value in extra.items() if value is not None},
        )


__all__ = [
    "AllowAllGuard",
    "AuditLog",
    "GuardChain",
    "GuardDecision",
    "InputGuard",
    "OutputGuard",
    "PolicyEngine",
    "PolicyRule",
    "TaintTracker",
    "detect_injection",
    "find_pii",
    "redact_text",
]
