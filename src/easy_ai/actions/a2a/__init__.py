"""A2A（Agent2Agent）：卡片发现、客户端、服务端。

默认关闭（``features.a2a=false``）。服务端只暴露声明过的能力；
出网客户端复用 ``actions.netguard`` 的白名单与私网拦截。
"""
from __future__ import annotations

from .card import CARD_PATHS, AgentCard, AgentSkill
from .client import A2AClient
from .server import A2AServer

__all__ = ["A2AClient", "A2AServer", "AgentCard", "AgentSkill", "CARD_PATHS"]
