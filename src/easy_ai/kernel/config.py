"""分层配置：默认值 → 用户文件 → profile → 环境变量 → 显式覆盖。

设计要点：
- 未知键只告警不报错（向前兼容）；
- 每个生效值都能回答「来自哪里」（``explain``）；
- 密钥用 ``${env:NAME}`` / ``${file:path}`` / ``${secret:NAME}`` 引用，日志不落明文；
- v1 配置（无 ``schema_version`` / ``1.0``）自动迁移到 v2，不丢旧键。
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .errors import ConfigError

_log = logging.getLogger(__name__)

SCHEMA_VERSION = "2.0"

DEFAULTS: Dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "profile": "local",
    "runtime": {
        "mode": "hybrid",
        "max_steps": 8,
        "timeout_s": 60,
        "workspace": ".",
        "data_dir": ".peasy",
    },
    "features": {
        "llm": False,
        # llm_primary：报告 P0-3 / 阶段 1 的开关口径（LLM 为默认生成核心）。
        # 与 llm 等价，两个名字都可打开通道；保留双名是为了「按报告命令启动可生效」。
        "llm_primary": False,
        "rag": False,
        "tools": False,
        "mcp": False,
        "a2a": False,
        "graph": False,
        "multiagent": False,
        "episodic_memory": False,
        "semantic_memory": False,
        "guard_model": False,
        "pii_redaction": False,
        "telemetry": False,
        "server": False,
        "web_ui": False,
        "plugin_discovery": False,
    },
    "models": {
        "default": "local-tiny",
        "providers": {
            "local-tiny": {"type": "local_tiny", "enabled": True, "model": "local-tiny"},
            "mock": {"type": "mock", "enabled": False, "model": "mock-1"},
            "openai": {
                "type": "openai_compat",
                "enabled": False,
                "base_url": "${env:OPENAI_BASE_URL}",
                "api_key": "${secret:OPENAI_API_KEY}",
                "model": "gpt-4.1-mini",
                "cost_per_1k_input": 0.4,
                "cost_per_1k_output": 1.6,
                "quality": 90,
                "latency_ms": 800,
            },
            "ollama": {
                "type": "ollama",
                "enabled": False,
                "base_url": "http://127.0.0.1:11434",
                "model": "qwen3:8b",
                "quality": 60,
                "latency_ms": 300,
            },
        },
        "router": {
            "strategy": "manual",
            "fallback": [],
            "fallback_on_error": True,
            "failure_threshold": 3,
            "cooldown_s": 60,
            "budget": {"max_tokens_per_turn": 4096, "max_cost_per_day": 0},
        },
    },
    "knowledge": {
        "enabled": False,
        "sources": [],
        "chunk": {"strategy": "heading", "size": 800, "overlap": 80},
        "index": {"backend": "sqlite", "path": ".peasy/index.sqlite3"},
        "retrieval": {"mode": "bm25", "top_k": 8, "rerank": False},
    },
    "memory": {
        "store": {"backend": "json", "path": ".peasy/memory.json"},
        "working_tokens": 4096,
        "session": {"enabled": True, "max_history": 10, "ttl_minutes": 30},
        "episodic": {"enabled": False, "store": "json"},
        "semantic": {"enabled": False, "store": "json", "decay_days": 90},
        "consolidate": {"enabled": False, "schedule": "manual"},
        "audit": {"path": ""},
    },
    "tools": {
        "enabled": False,
        "allow": [],
        "deny": ["exec", "pay"],
        "allow_hosts": [],
        "allow_private_hosts": False,
        "allow_ports": [80, 443],
        "timeout_s": 10,
        "max_output_chars": 20000,
        "approval": {"mode": "ask", "min_risk": "exec", "ttl_s": 300, "secret": ""},
        "sandbox": {
            "type": "subprocess",
            "network": False,
            "timeout_s": 10,
            "root": "",
            "allow_symlinks": False,
            "max_file_bytes": 1048576,
        },
    },
    "mcp": {
        "enabled": False,
        "protocol_version": "2026-07-28",
        "compat": True,
        "timeout_s": 20,
        "servers": {},
    },
    "orchestration": {
        "max_steps": 32,
        "timeout_s": 120,
        "checkpoint": {"backend": "json", "dir": ".peasy/runs"},
    },
    "agents": {"dir": "agents", "max_steps": 8},
    "a2a": {"enabled": False, "timeout_s": 20, "allow_private_hosts": False},
    "quality": {
        "model_dir": ".peasy/models/quality",
        "accept_threshold": 0.75,
        "escalate_threshold": 0.55,
        "tokenizer": {"kind": "char"},
        "bridge": {"timeout_s": 30},
    },
    "guardrails": {
        "input": {"max_chars": 8000, "injection": "rules", "deny_trusted_threshold": 1,
                  "deny_untrusted_threshold": 1},
        "output": {"pii": False, "citation_required": False, "redact_secrets": True, "max_chars": 0},
        "policy": {"rules": []},
        "audit": {"enabled": False, "path": ".peasy/audit.jsonl"},
    },
    "evaluation": {"min_agreement": 0.6, "report_dir": ".peasy/eval", "min_accuracy": 0.0},
    "telemetry": {
        "enabled": False,
        "exporter": "jsonl",
        "path": ".peasy/traces.jsonl",
        "capture_content": False,
        "max_value_chars": 512,
    },
    "server": {
        "enabled": False,
        "host": "127.0.0.1",
        "port": 8765,
        "token": "",
        "max_body_bytes": 1048576,
        "cors": "",
        "web": True,
        "stream_ttl_s": 120,
        "stream_wait_s": 15,
    },
    "plugins": {"discovery": False, "paths": [], "allow": []},
}

_SECRET_PATTERN = re.compile(r"^\$\{(env|file|secret):([^}]+)\}$")
_ENV_PREFIX = "PEASY__"
_TELEMETRY_EXPORTERS = {"jsonl", "console", "otlp-http-json"}


def _deep_merge(
    base: Dict[str, Any],
    patch: Dict[str, Any],
    source: str,
    path: str,
    sources: Dict[str, str],
) -> Dict[str, Any]:
    """把 patch 合并进 base；list 替换，dict 递归。"""
    for key, value in patch.items():
        child = f"{path}.{key}" if path else key
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value, source, child, sources)
        else:
            base[key] = copy.deepcopy(value)
            sources[child] = source
    return base


def _parse_env_value(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return ""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return raw


@dataclass
class ValidationResult:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def __bool__(self) -> bool:
        return self.ok


class Config:
    """一份已合并、可解释、可校验的配置。"""

    def __init__(self, data: Dict[str, Any], sources: Optional[Dict[str, str]] = None,
                 path: Optional[str] = None) -> None:
        self.data = data
        self._sources = dict(sources or {"*": "runtime"})
        self.path = path

    # ------------------------------------------------------------------
    # 加载
    # ------------------------------------------------------------------
    @classmethod
    def load(
        cls,
        path: Optional[str] = None,
        *,
        overrides: Optional[Dict[str, Any]] = None,
        use_env: bool = True,
        profile: Optional[str] = None,
    ) -> "Config":
        data: Dict[str, Any] = copy.deepcopy(DEFAULTS)
        sources: Dict[str, str] = {key: "defaults" for key in DEFAULTS}

        resolved: Optional[Path] = Path(path).expanduser() if path else None
        if resolved and resolved.is_file():
            raw = cls._read_json(resolved)
            raw = cls._migrate(raw, str(resolved))
            _deep_merge(data, raw, str(resolved), "", sources)
        elif resolved:
            raise ConfigError(f"配置文件不存在：{resolved}")

        profile_name = profile or data.get("profile") or "local"
        profile_file = cls._profile_path(resolved, profile_name)
        if profile_file and profile_file.is_file():
            raw = cls._read_json(profile_file)
            raw = cls._migrate(raw, str(profile_file))
            _deep_merge(data, raw, str(profile_file), "", sources)
            data["profile"] = profile_name

        if use_env:
            cls._apply_env(data, sources)

        if overrides:
            _deep_merge(data, copy.deepcopy(overrides), "overrides", "", sources)

        data["schema_version"] = SCHEMA_VERSION
        return cls(data, sources, path=str(resolved) if resolved else None)

    @staticmethod
    def _read_json(path: Path) -> Dict[str, Any]:
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"读取配置失败：{path}：{exc}") from exc
        if not isinstance(payload, dict):
            raise ConfigError(f"配置根节点必须是对象：{path}")
        return payload

    @staticmethod
    def _profile_path(base: Optional[Path], profile: str) -> Optional[Path]:
        if not profile or profile == "local":
            return None
        root = base.parent if base else Path.cwd()
        return root / "config" / "profiles" / f"{profile}.json"

    @staticmethod
    def _migrate(raw: Dict[str, Any], source: str) -> Dict[str, Any]:
        """v1 → v2：补 features / runtime 等段，保留 rules / safety 等旧键。"""
        version = str(raw.get("schema_version", "1.0"))
        if version == SCHEMA_VERSION:
            return raw
        if version not in {"1.0", "0.0", "1"}:
            _log.warning("未知配置版本 %s（%s），按 v1 迁移", version, source)
        migrated = copy.deepcopy(raw)
        migrated.setdefault("features", copy.deepcopy(DEFAULTS["features"]))
        migrated.setdefault("runtime", copy.deepcopy(DEFAULTS["runtime"]))
        migrated["schema_version"] = SCHEMA_VERSION
        return migrated

    @classmethod
    def _apply_env(cls, data: Dict[str, Any], sources: Dict[str, str]) -> None:
        for key, raw in os.environ.items():
            if not key.startswith(_ENV_PREFIX):
                continue
            parts = [part.lower() for part in key[len(_ENV_PREFIX):].split("__") if part]
            if not parts:
                continue
            cursor: Dict[str, Any] = data
            for part in parts[:-1]:
                node = cursor.get(part)
                if not isinstance(node, dict):
                    node = {}
                    cursor[part] = node
                cursor = node
            cursor[parts[-1]] = _parse_env_value(raw)
            sources[".".join(parts)] = f"env:{key}"

    # ------------------------------------------------------------------
    # 访问
    # ------------------------------------------------------------------
    def get(self, path: str, default: Any = None) -> Any:
        cursor: Any = self.data
        for part in path.split(".") if path else []:
            if not isinstance(cursor, dict) or part not in cursor:
                return default
            cursor = cursor[part]
        return cursor

    def require(self, path: str) -> Any:
        sentinel = object()
        value = self.get(path, sentinel)
        if value is sentinel:
            raise ConfigError(f"缺少必需配置项：{path}")
        return value

    def section(self, name: str) -> Dict[str, Any]:
        value = self.data.get(name, {})
        return value if isinstance(value, dict) else {}

    @property
    def sources(self) -> Dict[str, str]:
        """点号路径 → 来源（defaults / 文件 / env / overrides）。"""
        return dict(self._sources)

    def explain(self, path: str) -> Dict[str, Any]:
        source = self._sources.get(path)
        if source is None:
            prefix = ".".join(path.split(".")[:-1])
            while prefix and source is None:
                source = self._sources.get(prefix)
                prefix = ".".join(prefix.split(".")[:-1])
        return {"path": path, "value": self.get(path), "source": source or "defaults"}

    def with_overrides(self, patch: Dict[str, Any]) -> "Config":
        data = copy.deepcopy(self.data)
        sources = dict(self._sources)
        _deep_merge(data, copy.deepcopy(patch), "overrides", "", sources)
        return Config(data, sources, path=self.path)

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    def validate(self) -> ValidationResult:
        result = ValidationResult()
        known = set(DEFAULTS)
        for key in self.data:
            if key not in known:
                result.warnings.append(f"未知顶层配置段：{key}")

        features = self.data.get("features")
        if not isinstance(features, dict):
            result.errors.append("features 必须是对象")
        else:
            for name, value in features.items():
                if not isinstance(value, bool):
                    result.errors.append(f"features.{name} 必须是布尔值")

        runtime = self.section("runtime")
        if not isinstance(runtime.get("max_steps"), int) or runtime.get("max_steps", 0) < 1:
            result.errors.append("runtime.max_steps 必须是 >=1 的整数")
        if not isinstance(runtime.get("timeout_s"), (int, float)) or runtime.get("timeout_s", 0) <= 0:
            result.errors.append("runtime.timeout_s 必须是正数")

        providers = self.get("models.providers", {})
        if not isinstance(providers, dict):
            result.errors.append("models.providers 必须是对象")
        else:
            for name, cfg in providers.items():
                if not isinstance(cfg, dict):
                    result.errors.append(f"models.providers.{name} 必须是对象")
                elif not isinstance(cfg.get("type"), str):
                    result.errors.append(f"models.providers.{name}.type 必须是字符串")

        chunk = self.section("knowledge").get("chunk", {})
        size = chunk.get("size", 0)
        overlap = chunk.get("overlap", 0)
        if not isinstance(size, int) or size <= 0:
            result.errors.append("knowledge.chunk.size 必须是正整数")
        if not isinstance(overlap, int) or overlap < 0:
            result.errors.append("knowledge.chunk.overlap 必须是 >=0 的整数")
        elif isinstance(size, int) and overlap >= size:
            result.errors.append("knowledge.chunk.overlap 必须小于 size")

        port = self.get("server.port")
        if not isinstance(port, int) or not 1 <= port <= 65535:
            result.errors.append("server.port 必须是 1-65535 的整数")
        if not isinstance(self.get("server.token"), str):
            result.errors.append("server.token 必须是字符串")
        max_body = self.get("server.max_body_bytes")
        if not isinstance(max_body, int) or max_body < 1024:
            result.errors.append("server.max_body_bytes 必须是 >=1024 的整数")
        for key in ("server.stream_ttl_s", "server.stream_wait_s"):
            value = self.get(key)
            if not isinstance(value, (int, float)) or value <= 0:
                result.errors.append(f"{key} 必须是正数")

        exporter = self.get("telemetry.exporter")
        if exporter not in _TELEMETRY_EXPORTERS:
            result.errors.append(
                f"telemetry.exporter 必须是 {sorted(_TELEMETRY_EXPORTERS)} 之一"
            )

        paths = self.get("plugins.paths")
        if not isinstance(paths, list):
            result.errors.append("plugins.paths 必须是列表")

        backend = self.get("memory.store.backend")
        if backend not in ("json", "sqlite"):
            result.errors.append("memory.store.backend 必须是 json 或 sqlite")
        working_tokens = self.get("memory.working_tokens")
        if not isinstance(working_tokens, int) or working_tokens < 256:
            result.errors.append("memory.working_tokens 必须是 >=256 的整数")

        index_backend = self.get("knowledge.index.backend")
        if index_backend not in ("memory", "sqlite"):
            result.errors.append("knowledge.index.backend 必须是 memory 或 sqlite")
        strategy = self.get("knowledge.chunk.strategy")
        if strategy not in ("fixed", "paragraph", "heading", "semantic", "parent_child"):
            result.errors.append("knowledge.chunk.strategy 取值非法")
        retrieval_mode = self.get("knowledge.retrieval.mode")
        if retrieval_mode not in ("bm25", "vector", "hybrid"):
            result.errors.append("knowledge.retrieval.mode 必须是 bm25 / vector / hybrid")

        ports = self.get("tools.allow_ports")
        if not isinstance(ports, list) or any(
            not isinstance(item, int) or not 1 <= item <= 65535 for item in ports
        ):
            result.errors.append("tools.allow_ports 必须是 1-65535 的整数列表")
        for key in ("tools.allow", "tools.deny", "tools.allow_hosts"):
            if not isinstance(self.get(key), list):
                result.errors.append(f"{key} 必须是列表")
        approval_mode = self.get("tools.approval.mode")
        if approval_mode not in ("ask", "always", "never"):
            result.errors.append("tools.approval.mode 必须是 ask / always / never")
        min_risk = self.get("tools.approval.min_risk")
        if min_risk not in ("read", "write", "exec", "net", "pay"):
            result.errors.append("tools.approval.min_risk 必须是 read/write/exec/net/pay")
        tool_timeout = self.get("tools.timeout_s")
        if not isinstance(tool_timeout, (int, float)) or tool_timeout <= 0:
            result.errors.append("tools.timeout_s 必须是正数")
        max_file_bytes = self.get("tools.sandbox.max_file_bytes")
        if not isinstance(max_file_bytes, int) or max_file_bytes <= 0:
            result.errors.append("tools.sandbox.max_file_bytes 必须是正整数")

        checkpoint_backend = self.get("orchestration.checkpoint.backend")
        if checkpoint_backend not in ("memory", "json"):
            result.errors.append("orchestration.checkpoint.backend 必须是 memory 或 json")
        orchestration_steps = self.get("orchestration.max_steps")
        if not isinstance(orchestration_steps, int) or orchestration_steps < 1:
            result.errors.append("orchestration.max_steps 必须是 >=1 的整数")
        agent_steps = self.get("agents.max_steps")
        if not isinstance(agent_steps, int) or agent_steps < 1:
            result.errors.append("agents.max_steps 必须是 >=1 的整数")
        accept = self.get("quality.accept_threshold")
        escalate = self.get("quality.escalate_threshold")
        for key, value in (("quality.accept_threshold", accept), ("quality.escalate_threshold", escalate)):
            if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                result.errors.append(f"{key} 必须在 0..1 之间")
        if isinstance(accept, (int, float)) and isinstance(escalate, (int, float)) and accept <= escalate:
            result.errors.append("quality.accept_threshold 必须大于 escalate_threshold")
        if not isinstance(self.get("quality.tokenizer"), dict):
            result.errors.append("quality.tokenizer 必须是对象")

        if not isinstance(self.get("guardrails.input.max_chars"), int) or self.get("guardrails.input.max_chars") < 1:
            result.errors.append("guardrails.input.max_chars 必须是正整数")
        if not isinstance(self.get("guardrails.policy.rules"), list):
            result.errors.append("guardrails.policy.rules 必须是列表")
        else:
            for index, rule in enumerate(self.get("guardrails.policy.rules") or []):
                if not isinstance(rule, dict) or not rule.get("id"):
                    result.errors.append(f"guardrails.policy.rules[{index}] 缺少 id")
                elif rule.get("action") not in ("deny", "ask", "allow"):
                    result.errors.append(f"guardrails.policy.rules[{index}] 的 action 非法")
        agreement = self.get("evaluation.min_agreement")
        if not isinstance(agreement, (int, float)) or not 0 <= agreement <= 1:
            result.errors.append("evaluation.min_agreement 必须在 0..1 之间")
        max_value = self.get("telemetry.max_value_chars")
        if not isinstance(max_value, int) or max_value < 16:
            result.errors.append("telemetry.max_value_chars 必须是 >=16 的整数")

        protocol = self.get("mcp.protocol_version")
        if protocol not in ("2026-07-28", "2025-06-18", "2025-03-26"):
            result.errors.append("mcp.protocol_version 取值非法")
        servers = self.get("mcp.servers")
        if not isinstance(servers, dict):
            result.errors.append("mcp.servers 必须是对象")
        else:
            for name, cfg in servers.items():
                if not isinstance(cfg, dict):
                    result.errors.append(f"mcp.servers.{name} 必须是对象")
                elif not isinstance(cfg.get("command", []), (list, str)):
                    result.errors.append(f"mcp.servers.{name}.command 必须是列表或字符串")

        return result

    # ------------------------------------------------------------------
    # 密钥
    # ------------------------------------------------------------------
    @staticmethod
    def resolve_secret(value: Any) -> Any:
        """解析 ``${env:NAME}`` / ``${file:path}`` / ``${secret:NAME}``。

        ``secret`` 先查环境变量，再回退到同名 ``env``；找不到返回空串。
        """
        if not isinstance(value, str):
            return value
        match = _SECRET_PATTERN.match(value.strip())
        if not match:
            return value
        kind, target = match.group(1), match.group(2)
        if kind in {"env", "secret"}:
            return os.environ.get(target, "")
        try:
            return Path(target).expanduser().read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    # ------------------------------------------------------------------
    # 输出
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)

    def save(self, path: str) -> None:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(self.data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    def __repr__(self) -> str:
        return f"<Config schema={self.data.get('schema_version')} profile={self.data.get('profile')}>"
