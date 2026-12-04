"""审批令牌：HMAC 签名、绑定参数、一次性、带过期。

为什么不用「布尔开关」：审批必须**绑定到那一次具体调用**。若只记
「用户批准了 read_file」，第二个不同的参数就能复用；令牌里同时放工具名、
参数摘要、随机 nonce 与过期时间，任何一项不匹配都拒绝，nonce 用过即作废，
从而同时挡住**越权换参**与**重放**。

密钥来源顺序：``tools.approval.secret`` → 环境变量 ``PEASY_APPROVAL_SECRET``
→ ``<runtime_dir>/approval.secret``（首次自动生成，权限 0600）。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from ..kernel.errors import ApprovalRequired

_log = logging.getLogger(__name__)

TOKEN_PREFIX = "peasy1"
_SECRET_FILE = "approval.secret"
_USED_FILE = "approvals.used.json"


def canonical_args(args: Mapping[str, Any] | None) -> str:
    return json.dumps(dict(args or {}), ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def args_digest(args: Mapping[str, Any] | None) -> str:
    return hashlib.sha256(canonical_args(args).encode("utf-8")).hexdigest()[:32]


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


class ApprovalManager:
    def __init__(
        self,
        secret: bytes,
        *,
        ttl_s: float = 300.0,
        store_path: Optional[Path] = None,
    ) -> None:
        if not secret:
            raise ValueError("审批密钥不能为空")
        self._secret = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._used: Dict[str, float] = {}
        self.store_path = Path(store_path) if store_path else None
        self._load()

    # ------------------------------------------------------------------
    # 构造
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: Any) -> "ApprovalManager":
        ttl = float(config.get("tools.approval.ttl_s", 300) or 300)
        runtime_dir = Path(str(config.get("runtime.data_dir", ".peasy") or ".peasy"))
        configured = config.get("tools.approval.secret") or os.environ.get("PEASY_APPROVAL_SECRET", "")
        if configured:
            return cls(str(configured), ttl_s=ttl, store_path=runtime_dir / _USED_FILE)

        secret_path = runtime_dir / _SECRET_FILE
        if secret_path.exists():
            secret = secret_path.read_text(encoding="utf-8").strip()
            if secret:
                return cls(secret, ttl_s=ttl, store_path=runtime_dir / _USED_FILE)

        secret = secrets.token_urlsafe(32)
        try:
            secret_path.parent.mkdir(parents=True, exist_ok=True)
            secret_path.write_text(secret, encoding="utf-8")
            try:
                os.chmod(secret_path, 0o600)
            except OSError:  # pragma: no cover - Windows ACL 不受 chmod 控制
                pass
        except OSError as exc:  # pragma: no cover - 只读环境
            _log.warning("审批密钥无法落盘（%s），本次进程内临时生成", exc)
        return cls(secret, ttl_s=ttl, store_path=runtime_dir / _USED_FILE)

    # ------------------------------------------------------------------
    # 签发 / 核销
    # ------------------------------------------------------------------
    def issue(
        self,
        tool: str,
        args: Mapping[str, Any] | None = None,
        *,
        risk: str = "read",
        ttl_s: Optional[float] = None,
        now: Optional[float] = None,
    ) -> str:
        ttl = float(ttl_s if ttl_s is not None else self.ttl_s)
        clock = float(now if now is not None else time.time())
        payload = {
            "t": str(tool),
            "a": args_digest(args),
            "n": secrets.token_urlsafe(12),
            "e": int(clock + max(1.0, ttl)),
            "r": str(risk),
        }
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        signature = hmac.new(self._secret, body, hashlib.sha256).digest()
        return f"{TOKEN_PREFIX}.{_b64(body)}.{_b64(signature)}"

    def _decode(self, token: str) -> Dict[str, Any]:
        text = str(token or "").strip()
        parts = text.split(".")
        if len(parts) != 3 or parts[0] != TOKEN_PREFIX:
            raise ApprovalRequired("审批令牌格式不正确", details={"reason": "malformed"})
        try:
            body = _unb64(parts[1])
            signature = _unb64(parts[2])
        except (ValueError, TypeError) as exc:
            raise ApprovalRequired("审批令牌无法解码", details={"reason": "decode"}) from exc
        expected = hmac.new(self._secret, body, hashlib.sha256).digest()
        if not hmac.compare_digest(signature, expected):
            raise ApprovalRequired("审批令牌签名不匹配", details={"reason": "signature"})
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApprovalRequired("审批令牌负载损坏", details={"reason": "payload"}) from exc
        return payload

    def verify(self, token: str, tool: str, args: Mapping[str, Any] | None = None) -> Dict[str, Any]:
        payload = self._decode(token)
        if payload.get("t") != str(tool):
            raise ApprovalRequired(
                "审批令牌与工具不匹配", details={"expected": payload.get("t"), "got": tool}
            )
        if payload.get("a") != args_digest(args):
            raise ApprovalRequired(
                "审批令牌与本次参数不匹配（参数被改动或复用）", details={"reason": "args"}
            )
        if int(payload.get("e", 0)) < int(time.time()):
            raise ApprovalRequired("审批令牌已过期", details={"expired_at": payload.get("e")})
        nonce = str(payload.get("n", ""))
        with self._lock:
            if nonce in self._used:
                raise ApprovalRequired("审批令牌已被使用（重放被拒绝）", details={"reason": "replay"})
        return payload

    def consume(self, token: str, tool: str, args: Mapping[str, Any] | None = None) -> Dict[str, Any]:
        payload = self.verify(token, tool, args)
        nonce = str(payload.get("n", ""))
        with self._lock:
            if nonce in self._used:
                raise ApprovalRequired("审批令牌已被使用（重放被拒绝）", details={"reason": "replay"})
            self._used[nonce] = float(payload.get("e", 0)) + 1.0
            self._flush_locked()
        return payload

    # ------------------------------------------------------------------
    # 持久化（跨进程 CLI 需要）
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not self.store_path or not self.store_path.exists():
            return
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            used = data.get("used") or {}
            now = time.time()
            self._used = {
                str(key): float(value)
                for key, value in used.items()
                if isinstance(value, (int, float)) and float(value) > now
            }
        except (OSError, ValueError, TypeError) as exc:  # pragma: no cover - 损坏时重建
            _log.warning("审批台账读取失败，按空台账继续：%s", exc)
            self._used = {}

    def _flush_locked(self) -> None:
        if not self.store_path:
            return
        now = time.time()
        self._used = {key: value for key, value in self._used.items() if value > now}
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps({"used": self._used}, ensure_ascii=False, indent=2)
            temp = self.store_path.with_suffix(".tmp")
            temp.write_text(payload, encoding="utf-8")
            os.replace(temp, self.store_path)
        except OSError as exc:  # pragma: no cover - 只读环境
            _log.warning("审批台账写入失败：%s", exc)

    def describe(self) -> Dict[str, Any]:
        return {"ttl_s": self.ttl_s, "used_nonces": len(self._used), "store": str(self.store_path or "")}


__all__ = ["ApprovalManager", "args_digest", "canonical_args"]
