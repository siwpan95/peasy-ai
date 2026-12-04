"""出网守卫：协议、端口、域名白名单、私网地址拦截（SSRF）。

局限要说清：DNS 解析与真正连接之间存在 TOCTOU 窗口，攻击者可用 DNS rebinding
绕过「解析后检查」。这里做的是**默认拒绝 + 解析期拦截**，能挡住直连 IP、
localhost、内网域名与重定向跳转，但不能替代出口防火墙。生产环境仍应在网络层封禁。
"""
from __future__ import annotations

import ipaddress
import socket
from fnmatch import fnmatch
from typing import Iterable, List, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

from ..kernel.errors import PolicyDenied

ALLOWED_SCHEMES = ("http", "https")
DEFAULT_PORTS = {"http": 80, "https": 443}


def _normalize_host(host: str) -> str:
    text = str(host or "").strip().strip("[]").lower().rstrip(".")
    if not text:
        raise PolicyDenied("URL 缺少主机名")
    return text


def host_allowed(host: str, patterns: Sequence[str]) -> bool:
    """``*.example.com`` 匹配子域；``example.com`` 只匹配自身。"""
    target = _normalize_host(host)
    for pattern in patterns:
        rule = str(pattern or "").strip().lower()
        if not rule:
            continue
        if rule == "*":
            return True
        if rule.startswith("*."):
            suffix = rule[1:]  # ".example.com"
            if target.endswith(suffix) and target != suffix.lstrip("."):
                return True
            continue
        if fnmatch(target, rule):
            return True
    return False


def _is_blocked_ip(text: str) -> bool:
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    return bool(
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


def resolve_addresses(host: str, port: int) -> List[str]:
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise PolicyDenied(f"域名无法解析：{host}（{exc}）") from exc
    addresses = []
    for info in infos:
        address = info[4][0]
        if address not in addresses:
            addresses.append(address)
    return addresses


def check_url(
    url: str,
    allow_hosts: Iterable[str],
    *,
    allow_private: bool = False,
    allow_ports: Sequence[int] = (80, 443),
    resolve: bool = True,
) -> str:
    """校验通过时返回规范化 URL；否则抛 ``PolicyDenied``。"""
    text = str(url or "").strip()
    if not text:
        raise PolicyDenied("URL 不能为空")
    parts = urlsplit(text)
    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise PolicyDenied(f"只允许 http/https，拒绝：{scheme or '(空)'}")
    if parts.username or parts.password:
        raise PolicyDenied("URL 不允许携带用户名或密码")

    host = _normalize_host(parts.hostname or "")
    port = parts.port or DEFAULT_PORTS[scheme]
    if allow_ports and port not in tuple(allow_ports):
        raise PolicyDenied(f"端口 {port} 不在允许列表 {tuple(allow_ports)}")

    patterns = [item for item in allow_hosts]
    if not host_allowed(host, patterns):
        raise PolicyDenied(
            f"主机不在白名单：{host}",
            details={"allow_hosts": patterns[:20]},
        )

    if not allow_private:
        literal_blocked = _is_blocked_ip(host)
        if literal_blocked:
            raise PolicyDenied(f"拒绝私网/回环地址：{host}")
        if resolve and not _looks_like_ip(host):
            for address in resolve_addresses(host, port):
                if _is_blocked_ip(address):
                    raise PolicyDenied(
                        f"域名 {host} 解析到私网地址 {address}，已拦截",
                        details={"address": address},
                    )

    netloc = host if parts.port is None else f"{host}:{parts.port}"
    return urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))


def _looks_like_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def check_redirect(from_url: str, to_url: str, allow_hosts: Iterable[str], **kwargs) -> str:
    base = urlsplit(from_url)
    target = urlsplit(to_url)
    merged = target
    if not target.scheme:
        merged = base._replace(path=target.path, query=target.query, fragment="")
    elif not target.netloc:
        merged = target._replace(netloc=base.netloc)
    return check_url(urlunsplit(merged), allow_hosts, **kwargs)


__all__ = ["ALLOWED_SCHEMES", "check_redirect", "check_url", "host_allowed", "resolve_addresses"]
