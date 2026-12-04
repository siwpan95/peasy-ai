"""工具执行器：把「开关 → 校验 → 权限 → 审批 → 执行 → 审计」串成一条直路。

约定：
- **策略违规抛异常**（``FeatureDisabled`` / ``PolicyDenied`` / ``ApprovalRequired``），
  调用方能据此区分「被拒绝」与「工具跑失败了」；
- **工具运行失败返回** ``ToolResult(ok=False)``，不抛异常，便于模型看到错误后重试；
- 审计只记事实（工具名、参数摘要、决策、耗时、结果码），不落完整参数值，
  避免把用户数据写进日志。
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from ..kernel.errors import ApprovalRequired, FeatureDisabled, PolicyDenied, ToolError
from .approval import ApprovalManager, args_digest
from .permissions import PermissionEngine
from .registry import ToolRegistry
from .sandbox import PathSandbox
from .types import ToolContext, ToolResult
from .validate import validate_args

_log = logging.getLogger(__name__)


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        *,
        config: Any = None,
        permissions: Optional[PermissionEngine] = None,
        approvals: Optional[ApprovalManager] = None,
        sandbox: Optional[PathSandbox] = None,
        guard: Any = None,
        events: Any = None,
        tracer: Any = None,
        audit_path: Optional[str] = None,
        default_timeout_s: float = 10.0,
    ) -> None:
        self.registry = registry
        self.config = config
        self.sandbox = sandbox
        if permissions is None and config is not None:
            permissions = PermissionEngine.from_config(config, sandbox)
        self.permissions = permissions or PermissionEngine(sandbox=sandbox)
        if approvals is None and config is not None:
            approvals = ApprovalManager.from_config(config)
        self.approvals = approvals
        self.guard = guard
        self.events = events
        self.tracer = tracer
        self.audit_path = audit_path
        self.default_timeout_s = float(default_timeout_s)
        self.stats: Dict[str, int] = {"calls": 0, "ok": 0, "failed": 0, "denied": 0}

    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config: Any,
        registry: Optional[ToolRegistry] = None,
        *,
        events: Any = None,
        guard: Any = None,
        tracer: Any = None,
    ) -> "ToolExecutor":
        runtime_dir = Path(str(config.get("runtime.data_dir", ".peasy") or ".peasy"))
        sandbox_cfg = config.get("tools.sandbox", {}) or {}
        root = sandbox_cfg.get("root") or config.get("runtime.workspace") or "."
        sandbox = PathSandbox(
            root,
            allow_symlinks=bool(sandbox_cfg.get("allow_symlinks", False)),
            max_bytes=int(sandbox_cfg.get("max_file_bytes", 1_048_576) or 1_048_576),
        )
        audit_path = None
        if bool(config.get("guardrails.audit.enabled", False)):
            audit_path = str(config.get("guardrails.audit.path", str(runtime_dir / "audit.jsonl")))
        return cls(
            registry if registry is not None else build_registry(config),
            config=config,
            sandbox=sandbox,
            guard=guard,
            events=events,
            tracer=tracer,
            audit_path=audit_path,
            default_timeout_s=float(config.get("tools.timeout_s", 10) or 10),
        )

    # ------------------------------------------------------------------
    def enabled(self) -> bool:
        if self.config is None:
            return True
        return bool(
            self.config.get("tools.enabled", False)
            or self.config.get("features.tools", False)
        )

    def require_enabled(self) -> None:
        if not self.enabled():
            raise FeatureDisabled(
                "工具能力未启用；把 features.tools 或 tools.enabled 设为 true 后重试",
                details={"feature": "tools"},
            )

    # ------------------------------------------------------------------
    def call(
        self,
        name: str,
        args: Mapping[str, Any] | None = None,
        *,
        approval: Optional[str] = None,
        ctx: Optional[ToolContext] = None,
        dry_run: bool = False,
    ) -> ToolResult:
        self.require_enabled()
        payload = dict(args or {})
        tool = self.registry.get(name)
        if tool is None:
            raise ToolError(f"未知工具：{name}", details={"known": self.registry.names()[:20]})
        spec = tool.spec

        errors = validate_args(spec.parameters, payload)
        if errors:
            raise ToolError(f"参数校验失败：{'；'.join(errors)}", details={"errors": errors})

        context = ctx or ToolContext(sandbox=self.sandbox)
        if context.sandbox is None:
            context.sandbox = self.sandbox
        if not context.run_id:
            context.run_id = uuid.uuid4().hex[:12]

        self.stats["calls"] += 1
        decision = self.permissions.evaluate(spec, payload)
        if decision.action == "deny":
            self.stats["denied"] += 1
            self._emit("tool.denied", {"tool": name, "reason": decision.reason, "risk": spec.risk})
            self._audit(name, payload, "deny", decision.reason, 0.0, error="POLICY_DENIED")
            raise PolicyDenied(
                f"工具 {name} 被策略拒绝：{decision.reason}",
                details={"tool": name, "risk": spec.risk, "reason": decision.reason},
            )

        if decision.action == "ask":
            if not approval:
                self.stats["denied"] += 1
                self._audit(name, payload, "ask", decision.reason, 0.0, error="APPROVAL_REQUIRED")
                raise ApprovalRequired(
                    f"工具 {name} 需要审批令牌：peasy tool approve {name} --args '<同参数 JSON>'",
                    details={
                        "tool": name,
                        "risk": spec.risk,
                        "args_digest": args_digest(payload),
                        "reason": decision.reason,
                    },
                )
            if self.approvals is None:
                raise ApprovalRequired("未配置审批管理器，无法核销令牌")
            self.approvals.consume(approval, name, payload)

        if self.guard is not None:
            check = getattr(self.guard, "check_action", None) or getattr(self.guard, "check", None)
            if check is not None:
                verdict = check({"tool": name, "args": payload, "risk": spec.risk})
                action = getattr(verdict, "action", "allow")
                if action == "deny":
                    self.stats["denied"] += 1
                    self._audit(name, payload, "deny", getattr(verdict, "reason", "guard"), 0.0, error="POLICY_DENIED")
                    raise PolicyDenied(
                        f"护栏拒绝 {name}：{getattr(verdict, 'reason', '')}",
                        details={"tool": name},
                    )

        if dry_run or context.dry_run:
            self.stats["ok"] += 1
            self._emit("tool.dry_run", {"tool": name, "risk": spec.risk})
            return ToolResult(
                ok=True,
                data={"dry_run": True, "tool": name, "risk": spec.risk, "args_digest": args_digest(payload)},
                metrics={"dry_run": True},
            )

        span = self._start_span(name, spec)
        started = time.perf_counter()
        try:
            result = self._run_with_timeout(tool, context, payload, float(spec.timeout_s or self.default_timeout_s))
        except ToolError as exc:
            self.stats["failed"] += 1
            self._end_span(span, "error", ok=False, error=exc.code)
            self._audit(name, payload, "allow", decision.reason, (time.perf_counter() - started) * 1000, error=exc.code)
            raise
        elapsed = (time.perf_counter() - started) * 1000
        result.metrics.setdefault("duration_ms", round(elapsed, 2))
        result.metrics.setdefault("tool", name)
        if result.ok:
            self.stats["ok"] += 1
        else:
            self.stats["failed"] += 1
        self._audit(
            name,
            payload,
            "allow",
            decision.reason,
            elapsed,
            error="" if result.ok else (result.error or "TOOL_ERROR"),
        )
        self._end_span(span, "ok" if result.ok else "error", ok=result.ok, duration_ms=round(elapsed, 2))
        self._emit("tool.called", {"tool": name, "ok": result.ok, "duration_ms": round(elapsed, 2)})
        return result

    # ------------------------------------------------------------------
    def _run_with_timeout(self, tool, ctx: ToolContext, args: Dict[str, Any], timeout_s: float) -> ToolResult:
        limit = max(0.1, float(timeout_s))
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="peasy-tool")
        try:
            future = pool.submit(tool.run, ctx, args)
            try:
                return future.result(timeout=limit)
            except FutureTimeout:
                future.cancel()
                raise ToolError(
                    f"工具 {tool.spec.name} 超时（{limit}s）",
                    details={"tool": tool.spec.name, "timeout_s": limit},
                )
        finally:
            # 不等待超时线程，避免把整个调用链拖死；线程为 daemon 语义的池线程
            pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def _start_span(self, name: str, spec: Any) -> Any:
        if self.tracer is None:
            return None
        try:
            return self.tracer.start_span(
                f"tool:{name}", "execute_tool", **{"tool.name": name, "tool.risk": spec.risk}
            )
        except Exception:  # pragma: no cover - 可观测不影响主流程
            return None

    def _end_span(self, span: Any, status: str, **attributes: Any) -> None:
        if span is None or self.tracer is None:
            return
        try:
            span.set(**attributes)
            self.tracer.end_span(span, status)
        except Exception:  # pragma: no cover
            return None

    def _emit(self, topic: str, payload: Dict[str, Any]) -> None:
        if self.events is None:
            return
        try:
            self.events.emit(topic, payload)
        except Exception as exc:  # pragma: no cover - 事件订阅方不应影响主流程
            _log.debug("事件投递失败 %s：%s", topic, exc)

    def _audit(
        self,
        tool: str,
        args: Mapping[str, Any],
        decision: str,
        reason: str,
        duration_ms: float,
        *,
        error: str = "",
    ) -> None:
        if not self.audit_path:
            return
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "tool": tool,
            "args_digest": args_digest(args),
            "decision": decision,
            "reason": reason,
            "duration_ms": round(duration_ms, 2),
            "error": error,
        }
        try:
            path = Path(self.audit_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:  # pragma: no cover - 只读环境
            _log.warning("审计写入失败：%s", exc)

    # ------------------------------------------------------------------
    def describe(self) -> List[Dict[str, Any]]:
        allowed = self.permissions.allow or None
        denied = self.permissions.deny or None
        return self.registry.describe(allow=allowed, deny=denied)


def build_registry(config: Any) -> ToolRegistry:
    from .builtin import build_builtin_tools

    registry = ToolRegistry()
    sandbox_cfg = config.get("tools.sandbox", {}) or {}
    for item in build_builtin_tools(
        config.get("tools.allow_hosts", []) or [],
        allow_private=bool(config.get("tools.allow_private_hosts", False)),
        allow_ports=config.get("tools.allow_ports", []) or [80, 443],
        timeout_s=float(config.get("tools.timeout_s", 10) or 10),
        max_file_bytes=int(sandbox_cfg.get("max_file_bytes", 1_048_576) or 1_048_576),
    ):
        registry.register(item)
    return registry


__all__ = ["ToolExecutor", "build_registry"]
