"""会话记忆：包装现有 SessionManager，保持同一套多轮语义。"""
from __future__ import annotations

from typing import Any, Dict, List

from ..ai.session import SessionManager


class SessionMemory:
    def __init__(self, max_history: int = 10, ttl_minutes: int = 30) -> None:
        self._manager = SessionManager(max_history=max_history, ttl_minutes=ttl_minutes)

    def record(self, session_id: str, user_input: str, bot_reply: str) -> None:
        self._manager.record(session_id, user_input, bot_reply)

    def history(self, session_id: str, n: int = 5) -> List[Dict[str, Any]]:
        return [
            {"user": turn.user_input, "assistant": turn.bot_reply, "ts": turn.timestamp}
            for turn in self._manager.get_history(session_id, n)
        ]

    def context(self, session_id: str) -> Dict[str, Any]:
        return self._manager.get_context(session_id)

    def list_sessions(self) -> List[str]:
        return self._manager.list_sessions()

    def delete(self, session_id: str) -> bool:
        return self._manager.delete_session(session_id)

    @property
    def count(self) -> int:
        return self._manager.session_count
