"""A2A 客户端：卡片发现 + JSON-RPC 调用。

出网仍走 ``netguard``：域名必须在白名单里，私网默认拒绝（本地联调把
``allow_private`` 打开即可）。这里不复制一份 URL 校验逻辑，避免两套规则漂移。
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urljoin

from ...kernel.errors import ProtocolError
from ..netguard import check_redirect, check_url
from .card import CARD_PATHS, AgentCard

_A2A_METHODS = {
    "send": "message/send",
    "stream": "message/stream",
    "get": "tasks/get",
    "cancel": "tasks/cancel",
}


class _GuardedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_hosts: Sequence[str], allow_private: bool, allow_ports: Optional[Sequence[int]]) -> None:
        self.allow_hosts = list(allow_hosts)
        self.allow_private = allow_private
        self.allow_ports = tuple(allow_ports or (80, 443))

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        check_redirect(
            req.full_url,
            newurl,
            self.allow_hosts,
            allow_private=self.allow_private,
            allow_ports=self.allow_ports,
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class A2AClient:
    def __init__(
        self,
        base_url: str,
        *,
        allow_hosts: Sequence[str],
        allow_private: bool = False,
        allow_ports: Optional[Sequence[int]] = None,
        timeout_s: float = 20.0,
        card_path: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.allow_hosts = list(allow_hosts)
        self.allow_private = bool(allow_private)
        self.allow_ports = tuple(allow_ports or (80, 443))
        self.timeout_s = float(timeout_s)
        self.card_path = card_path
        self.card: Optional[AgentCard] = None

    # ------------------------------------------------------------------
    def _url(self, path: str) -> str:
        return check_url(
            urljoin(self.base_url + "/", path.lstrip("/")),
            self.allow_hosts,
            allow_private=self.allow_private,
            allow_ports=self.allow_ports,
            resolve=not self.allow_private,
        )

    def _request(self, url: str, *, data: Optional[bytes] = None, headers: Optional[Dict[str, str]] = None) -> bytes:
        safe = check_url(
            url,
            self.allow_hosts,
            allow_private=self.allow_private,
            allow_ports=self.allow_ports,
            resolve=not self.allow_private,
        )
        opener = urllib.request.build_opener(
            _GuardedRedirect(self.allow_hosts, self.allow_private, self.allow_ports)
        )
        request = urllib.request.Request(
            safe,
            data=data,
            method="POST" if data is not None else "GET",
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                **(headers or {}),
            },
        )
        try:
            with opener.open(request, timeout=self.timeout_s) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:500].decode("utf-8", "replace")
            raise ProtocolError(f"A2A HTTP {exc.code}：{detail}", details={"url": safe}) from exc
        except urllib.error.URLError as exc:
            raise ProtocolError(f"A2A 请求失败：{exc.reason}", details={"url": safe}) from exc

    # ------------------------------------------------------------------
    def discover(self) -> AgentCard:
        paths = [self.card_path] if self.card_path else list(CARD_PATHS)
        errors: List[str] = []
        for path in paths:
            try:
                raw = self._request(self._url(path))
                card = AgentCard.from_json(raw.decode("utf-8", "replace"))
            except (ProtocolError, ValueError) as exc:
                errors.append(f"{path}: {exc}")
                continue
            self.card = card
            return card
        raise ProtocolError(
            "未发现 agent card",
            details={"tried": paths, "errors": errors, "base_url": self.base_url},
        )

    def rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
            ensure_ascii=False,
        ).encode("utf-8")
        raw = self._request(self.base_url + "/", data=payload)
        try:
            message = json.loads(raw.decode("utf-8", "replace"))
        except ValueError as exc:
            raise ProtocolError(f"A2A 响应不是 JSON：{exc}") from exc
        if message.get("error"):
            error = message["error"]
            raise ProtocolError(
                f"A2A 错误 {error.get('code')}：{error.get('message')}",
                details={"data": error.get("data")},
            )
        return message.get("result")

    # ------------------------------------------------------------------
    def send_message(self, text: str, *, context_id: Optional[str] = None, task_id: Optional[str] = None) -> Dict[str, Any]:
        message: Dict[str, Any] = {
            "role": "user",
            "parts": [{"kind": "text", "text": str(text)}],
            "messageId": f"msg-{abs(hash((text, context_id, task_id))) & 0xFFFFFF:06x}",
        }
        if context_id:
            message["contextId"] = context_id
        if task_id:
            message["taskId"] = task_id
        return self.rpc(_A2A_METHODS["send"], {"message": message})

    def get_task(self, task_id: str) -> Dict[str, Any]:
        return self.rpc(_A2A_METHODS["get"], {"id": str(task_id)})

    def cancel_task(self, task_id: str) -> Dict[str, Any]:
        return self.rpc(_A2A_METHODS["cancel"], {"id": str(task_id)})


__all__ = ["A2AClient"]
