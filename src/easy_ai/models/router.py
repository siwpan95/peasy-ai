"""模型路由：按策略选 provider，失败回退，熔断与预算。"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from ..kernel.config import Config
from ..kernel.errors import BudgetExceeded, ProviderError
from .providers import create_provider
from .types import ChatRequest, ChatResponse, Usage
from .usage import UsageMeter, cost_of, estimate_messages_tokens, estimate_tokens

_log = logging.getLogger(__name__)


@dataclass
class RouteRequirements:
    tools: bool = False
    json_schema: bool = False
    streaming: bool = False
    embeddings: bool = False
    context_tokens: int = 0


@dataclass
class RouteTarget:
    name: str
    type: str
    provider: Any
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def model(self) -> str:
        return str(self.config.get("model", ""))


class Budget:
    """单轮 token 与单日成本上限；0 表示不限制。"""

    def __init__(self, max_tokens_per_turn: int = 0, max_cost_per_day: float = 0.0) -> None:
        self.max_tokens_per_turn = int(max_tokens_per_turn or 0)
        self.max_cost_per_day = float(max_cost_per_day or 0.0)
        self.used_tokens = 0
        self.used_cost = 0.0

    def check(self, estimated_tokens: int) -> None:
        if self.max_tokens_per_turn and estimated_tokens > self.max_tokens_per_turn:
            raise BudgetExceeded(
                f"单轮 token 预算超限：预计 {estimated_tokens} > {self.max_tokens_per_turn}",
                details={"estimated": estimated_tokens, "limit": self.max_tokens_per_turn},
            )
        if self.max_cost_per_day and self.used_cost >= self.max_cost_per_day:
            raise BudgetExceeded(
                f"单日成本预算已用尽：{self.used_cost:.4f} / {self.max_cost_per_day}",
                details={"used": self.used_cost, "limit": self.max_cost_per_day},
            )

    def record(self, usage: Usage) -> None:
        self.used_tokens += usage.total_tokens
        self.used_cost += usage.cost

    def to_dict(self) -> dict:
        return {
            "max_tokens_per_turn": self.max_tokens_per_turn,
            "max_cost_per_day": self.max_cost_per_day,
            "used_tokens": self.used_tokens,
            "used_cost": round(self.used_cost, 6),
        }


class CircuitBreaker:
    def __init__(self, threshold: int = 3, cooldown_s: float = 60.0) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self._failures: Dict[str, int] = {}
        self._until: Dict[str, float] = {}
        self._lock = threading.Lock()

    def allow(self, name: str) -> bool:
        with self._lock:
            until = self._until.get(name, 0.0)
            if until and time.monotonic() < until:
                return False
            if until:
                self._until.pop(name, None)
                self._failures.pop(name, None)
            return True

    def record_success(self, name: str) -> None:
        with self._lock:
            self._failures.pop(name, None)
            self._until.pop(name, None)

    def record_failure(self, name: str) -> None:
        with self._lock:
            count = self._failures.get(name, 0) + 1
            self._failures[name] = count
            if count >= self.threshold:
                self._until[name] = time.monotonic() + self.cooldown_s

    def state(self) -> Dict[str, dict]:
        with self._lock:
            return {
                name: {"failures": count, "open_until": self._until.get(name, 0.0)}
                for name, count in self._failures.items()
            }


class ModelRouter:
    """按配置装配 provider，并提供 pick / chat / stream / embed。"""

    STRATEGIES = ("manual", "cost_first", "quality_first", "latency_first", "round_robin")

    def __init__(self, config: Optional[Config] = None, *, meter: Optional[UsageMeter] = None) -> None:
        self.config = config or Config.load()
        self.providers: Dict[str, RouteTarget] = {}
        self._load_providers()
        router_cfg = self.config.get("models.router", {}) or {}
        self.strategy = str(router_cfg.get("strategy", "manual"))
        if self.strategy not in self.STRATEGIES:
            self.strategy = "manual"
        self.default = str(self.config.get("models.default", "") or "")
        self.fallback = [str(name) for name in (router_cfg.get("fallback") or [])]
        self.fallback_on_error = bool(router_cfg.get("fallback_on_error", True))
        budget_cfg = router_cfg.get("budget", {}) or {}
        self.budget = Budget(
            int(budget_cfg.get("max_tokens_per_turn", 0) or 0),
            float(budget_cfg.get("max_cost_per_day", 0.0) or 0.0),
        )
        self.breaker = CircuitBreaker(
            int(router_cfg.get("failure_threshold", 3) or 3),
            float(router_cfg.get("cooldown_s", 60) or 60),
        )
        self.meter = meter or UsageMeter()
        self.last_attempts: List[dict] = []
        self._rr_index = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 装配
    # ------------------------------------------------------------------
    def _load_providers(self) -> None:
        configs = self.config.get("models.providers", {}) or {}
        for name, cfg in configs.items():
            if not isinstance(cfg, dict):
                _log.warning("provider 配置不是对象，跳过：%s", name)
                continue
            resolved = dict(cfg)
            for key in ("base_url", "api_key", "model", "embedding_model", "model_dir"):
                if isinstance(resolved.get(key), str):
                    resolved[key] = Config.resolve_secret(resolved[key])
            type_name = str(resolved.get("type", ""))
            try:
                provider = create_provider(type_name, resolved)
            except Exception as exc:
                _log.warning("provider 创建失败 %s(%s)：%s", name, type_name, exc)
                continue
            self.providers[name] = RouteTarget(name=name, type=type_name, provider=provider, config=resolved)

    # ------------------------------------------------------------------
    # 选择
    # ------------------------------------------------------------------
    def _enabled(self, name: str) -> bool:
        return bool(self.providers[name].config.get("enabled", False))

    def _capable(self, target: RouteTarget, req: RouteRequirements) -> bool:
        try:
            caps = target.provider.capabilities()
        except Exception:
            return False
        checks = [
            (req.tools, caps.tools),
            (req.json_schema, caps.json_schema),
            (req.streaming, caps.streaming),
            (req.embeddings, caps.embeddings),
        ]
        if any(required and not available for required, available in checks):
            return False
        if req.context_tokens and caps.context_window < req.context_tokens:
            return False
        return True

    def _priority_order(self, strategy: Optional[str] = None) -> List[str]:
        strategy = strategy or self.strategy
        names = [name for name in self.providers if self._enabled(name)]
        if not names:
            return []

        def cost(name: str) -> float:
            cfg = self.providers[name].config
            return float(cfg.get("cost_per_1k_input", 0) or 0) + float(cfg.get("cost_per_1k_output", 0) or 0)

        def quality(name: str) -> float:
            return float(self.providers[name].config.get("quality", 50) or 50)

        def latency(name: str) -> float:
            return float(self.providers[name].config.get("latency_ms", 1000) or 1000)

        if strategy == "cost_first":
            names.sort(key=lambda n: (cost(n), latency(n)))
        elif strategy == "quality_first":
            names.sort(key=lambda n: (-quality(n), cost(n)))
        elif strategy == "latency_first":
            names.sort(key=lambda n: (latency(n), cost(n)))
        elif strategy == "round_robin":
            with self._lock:
                offset = self._rr_index % len(names)
                self._rr_index += 1
            names = names[offset:] + names[:offset]
        else:  # manual
            if self.default in names:
                names.remove(self.default)
                names.insert(0, self.default)

        for name in self.fallback:
            if name not in names and name in self.providers and self._enabled(name):
                names.append(name)
        return names

    def candidates(self, req: Optional[RouteRequirements] = None,
                   strategy: Optional[str] = None) -> List[RouteTarget]:
        req = req or RouteRequirements()
        result = []
        for name in self._priority_order(strategy):
            target = self.providers[name]
            if not target.provider.available():
                continue
            if not self.breaker.allow(name):
                continue
            if self._capable(target, req):
                result.append(target)
        return result

    def pick(self, req: Optional[RouteRequirements] = None,
             strategy: Optional[str] = None) -> RouteTarget:
        candidates = self.candidates(req, strategy)
        if not candidates:
            raise ProviderError(
                "没有可用的模型 provider；检查 models.providers 的 enabled / base_url / 能力声明",
                details={"providers": list(self.providers)},
            )
        return candidates[0]

    # ------------------------------------------------------------------
    # 调用
    # ------------------------------------------------------------------
    def chat(self, req: ChatRequest, strategy: Optional[str] = None) -> ChatResponse:
        estimated = estimate_messages_tokens(req.messages) + int(req.max_tokens or 0)
        self.budget.check(estimated)
        candidates = self.candidates(RouteRequirements(tools=bool(req.tools),
                                                       context_tokens=estimated), strategy)
        if not candidates:
            raise ProviderError("没有满足要求的模型 provider")
        self.last_attempts = []
        last_error: Optional[Exception] = None
        for target in candidates:
            try:
                response = target.provider.chat(req)
            except ProviderError as exc:
                last_error = exc
                self.breaker.record_failure(target.name)
                self.last_attempts.append({"provider": target.name, "ok": False, "error": exc.message})
                if not (exc.retryable or self.fallback_on_error):
                    raise
                continue
            except Exception as exc:  # pragma: no cover - 防御性
                last_error = exc
                self.breaker.record_failure(target.name)
                self.last_attempts.append({"provider": target.name, "ok": False, "error": str(exc)})
                if not self.fallback_on_error:
                    raise
                continue
            self.breaker.record_success(target.name)
            self.budget.record(response.usage)
            self.meter.record(response.usage, provider=target.name, model=response.model)
            self.last_attempts.append({"provider": target.name, "ok": True})
            return response
        raise ProviderError(
            f"所有 provider 均失败：{last_error}",
            details={"attempts": self.last_attempts},
        )

    def stream(self, req: ChatRequest, strategy: Optional[str] = None) -> Iterator[Any]:
        estimated = estimate_messages_tokens(req.messages)
        self.budget.check(estimated)
        candidates = self.candidates(RouteRequirements(tools=bool(req.tools),
                                                       streaming=True), strategy)
        if not candidates:
            raise ProviderError("没有支持流式的模型 provider")
        last_error: Optional[Exception] = None
        for target in candidates:
            produced = False
            pieces: List[str] = []
            try:
                for delta in target.provider.stream(req):
                    produced = True
                    if getattr(delta, "content", ""):
                        pieces.append(delta.content)
                    yield delta
            except ProviderError as exc:
                last_error = exc
                self.breaker.record_failure(target.name)
                if produced or not (exc.retryable or self.fallback_on_error):
                    raise
                continue
            self.breaker.record_success(target.name)
            usage = Usage(prompt_tokens=estimated, completion_tokens=estimate_tokens("".join(pieces)))
            usage.cost = cost_of(usage, target.config)
            self.budget.record(usage)
            self.meter.record(usage, provider=target.name, model=target.model)
            return
        raise ProviderError(f"所有 provider 流式均失败：{last_error}")

    def embed(self, texts: list[str], strategy: Optional[str] = None) -> list[list[float]]:
        candidates = self.candidates(RouteRequirements(embeddings=True), strategy)
        if not candidates:
            raise ProviderError("没有可用的嵌入 provider")
        last_error: Optional[Exception] = None
        for target in candidates:
            try:
                return target.provider.embed(texts)
            except ProviderError as exc:
                last_error = exc
                self.breaker.record_failure(target.name)
                if not (exc.retryable or self.fallback_on_error):
                    raise
        raise ProviderError(f"所有 provider 嵌入均失败：{last_error}")

    # ------------------------------------------------------------------
    # 描述
    # ------------------------------------------------------------------
    def describe(self) -> List[dict]:
        rows = []
        for name, target in self.providers.items():
            caps = target.provider.capabilities()
            rows.append(
                {
                    "name": name,
                    "type": target.type,
                    "enabled": self._enabled(name),
                    "available": target.provider.available(),
                    "model": target.model,
                    "strategy": self.strategy,
                    "capabilities": {
                        "tools": caps.tools,
                        "streaming": caps.streaming,
                        "json_schema": caps.json_schema,
                        "embeddings": caps.embeddings,
                        "rerank": caps.rerank,
                        "context_window": caps.context_window,
                    },
                    "circuit": self.breaker.state().get(name, {}),
                }
            )
        return rows

    def to_dict(self) -> dict:
        return {
            "default": self.default,
            "strategy": self.strategy,
            "fallback": list(self.fallback),
            "budget": self.budget.to_dict(),
            "usage": self.meter.to_dict(),
            "providers": self.describe(),
            "last_attempts": list(self.last_attempts),
        }
