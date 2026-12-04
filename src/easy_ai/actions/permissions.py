"""权限判定：默认拒绝、风险分级、参数级检查、审批要求。

判定顺序（前者优先，任一命中即返回）：
1. 风险黑名单（``tools.deny`` 里的 read/write/exec/net/pay）；
2. 工具名黑名单（fnmatch）；
3. 工具名白名单（非空时未命中即拒绝）；
4. 参数级检查：路径必须落在沙箱内、URL 必须过静态白名单；
5. 审批：按 ``tools.approval.mode`` 与 ``min_risk`` 决定 allow / ask。
"""
from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..kernel.errors import PolicyDenied
from .netguard import check_url
from .types import RISK_LEVELS, ToolSpec, risk_rank


@dataclass(frozen=True)
class PermissionDecision:
    action: str = "deny"  # allow / deny / ask
    reason: str = ""
    risk: str = "read"

    def __bool__(self) -> bool:
        return self.action == "allow"

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action, "reason": self.reason, "risk": self.risk}


class PermissionEngine:
    def __init__(
        self,
        *,
        allow: Optional[Sequence[str]] = None,
        deny: Optional[Sequence[str]] = None,
        allow_hosts: Optional[Sequence[str]] = None,
        allow_private_hosts: bool = False,
        allow_ports: Optional[Sequence[int]] = None,
        approval_mode: str = "ask",
        approval_min_risk: str = "exec",
        sandbox: Any = None,
        timeout_s: float = 10.0,
    ) -> None:
        self.allow = list(allow or [])
        self.deny = list(deny or [])
        self.allow_hosts = list(allow_hosts or [])
        self.allow_private_hosts = bool(allow_private_hosts)
        self.allow_ports = tuple(allow_ports or (80, 443))
        self.approval_mode = str(approval_mode or "ask").lower()
        self.approval_min_risk = str(approval_min_risk or "exec")
        self.sandbox = sandbox
        self.timeout_s = float(timeout_s)
        self._deny_risks = {item for item in self.deny if item in RISK_LEVELS}
        self._deny_names = [item for item in self.deny if item not in RISK_LEVELS]

    @classmethod
    def from_config(cls, config: Any, sandbox: Any = None) -> "PermissionEngine":
        return cls(
            allow=config.get("tools.allow", []) or [],
            deny=config.get("tools.deny", []) or [],
            allow_hosts=config.get("tools.allow_hosts", []) or [],
            allow_private_hosts=bool(config.get("tools.allow_private_hosts", False)),
            allow_ports=config.get("tools.allow_ports", []) or [80, 443],
            approval_mode=str(config.get("tools.approval.mode", "ask") or "ask"),
            approval_min_risk=str(config.get("tools.approval.min_risk", "exec") or "exec"),
            sandbox=sandbox,
            timeout_s=float(config.get("tools.timeout_s", 10) or 10),
        )

    # ------------------------------------------------------------------
    def evaluate(self, spec: ToolSpec, args: Mapping[str, Any] | None = None) -> PermissionDecision:
        args = dict(args or {})
        risk = spec.risk if spec.risk in RISK_LEVELS else "pay"

        if risk in self._deny_risks:
            return PermissionDecision("deny", f"风险等级 {risk} 在 deny 列表中", risk)

        if any(fnmatch(spec.name, pattern) for pattern in self._deny_names):
            return PermissionDecision("deny", f"工具 {spec.name} 命中 deny 规则", risk)

        if self.allow and not any(fnmatch(spec.name, pattern) for pattern in self.allow):
            return PermissionDecision("deny", f"工具 {spec.name} 不在 allow 白名单内", risk)

        try:
            self._check_args(spec, args)
        except PolicyDenied as exc:
            return PermissionDecision("deny", exc.message, risk)

        if self.approval_mode == "always":
            return PermissionDecision("ask", "approval.mode=always，需要审批令牌", risk)
        if self.approval_mode == "never":
            return PermissionDecision("allow", "approval.mode=never", risk)
        if risk_rank(risk) >= risk_rank(self.approval_min_risk):
            return PermissionDecision(
                "ask", f"风险 {risk} >= {self.approval_min_risk}，需要审批令牌", risk
            )
        return PermissionDecision("allow", "命默认策略", risk)

    # ------------------------------------------------------------------
    def _check_args(self, spec: ToolSpec, args: Mapping[str, Any]) -> None:
        if spec.risk in ("read", "write") and "path" in args:
            if self.sandbox is None:
                raise PolicyDenied("未配置沙箱，拒绝文件类调用")
            self.sandbox.resolve(str(args["path"]), must_exist=spec.risk == "read")

        if spec.risk == "net" and "url" in args:
            check_url(
                str(args["url"]),
                self.allow_hosts,
                allow_private=self.allow_private_hosts,
                allow_ports=self.allow_ports,
                resolve=False,
            )

    def explain(self, specs: Sequence[ToolSpec], sample_args: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for spec in specs:
            decision = self.evaluate(spec, sample_args or {})
            rows.append(
                {
                    "name": spec.name,
                    "risk": spec.risk,
                    "action": decision.action,
                    "reason": decision.reason,
                }
            )
        return rows


__all__ = ["PermissionDecision", "PermissionEngine"]
