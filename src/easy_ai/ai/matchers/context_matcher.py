"""上下文指代匹配：用会话历史解析「继续 / 它 / 这个」这类短输入。

2026-12-07 之前，pipeline 每轮都算 session_context（含 recent_history），
但没有任何 matcher 读它——上下文传下去是死的。这是第一个消费它的匹配器。

能力边界（不夸大）：规则链路没有生成能力，它能做的是「把指代接到上一轮
话题，再复用那一轮的规则回复」。回复仍是模板句，不是理解。
默认关闭，由配置 matchers.context.enabled 决定是否启用。
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional

from .base import BaseMatcher, MatchResult
from .registry import register_matcher


@register_matcher("context")
class ContextMatcher(BaseMatcher):
    """把指代型短输入解析到上一轮话题上。"""

    name = "ContextMatcher"

    #: 出现这些词且输入很短，才视为指代
    REFERENTIAL = ("继续", "然后呢", "还有吗", "再来", "它", "这个", "那个", "刚才")

    def can_process(self, text: str) -> bool:
        if not self.config.get("enabled", False):
            return False
        return bool(text and text.strip())

    def match(
        self,
        text: str,
        rules: List[Dict[str, Any]],
        session_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[MatchResult]:
        if not self.config.get("enabled", False):
            return None

        ctx = session_context or {}
        history = ctx.get("recent_history") or []
        if not history:
            return None

        stripped = text.strip()
        # 只处理短输入，避免把正常问句误判成指代
        if len(stripped) > 10:
            return None
        if not any(word in stripped for word in self.REFERENTIAL):
            return None

        last_user = self._last_user_text(history)
        if not last_user:
            return None

        # 把上一轮的用户输入再走一次规则；命中则复用它的回复
        for rule in rules:
            pattern = str(rule.get("pattern", ""))
            responses = rule.get("responses") or []
            if not pattern or not responses or pattern == ".*":
                continue
            try:
                if re.match(pattern, last_user, re.IGNORECASE):
                    return MatchResult(
                        reply=random.choice(responses),
                        confidence=float(self.config.get("confidence", 0.75)),
                        source=self.name,
                        metadata={"resolved_from": last_user[:40]},
                    )
            except re.error:
                continue
        return None

    @staticmethod
    def _last_user_text(history) -> str:
        """从 recent_history 取最后一条用户输入。

        兼容两种载体：session.Turn（字段 user_input / bot_reply）与 dict
        （可能用 user_input，也可能用 text / content）。2026-12-07 之前
        按 role/text 取，对 Turn 全部落空，匹配器命中率恒为 0。
        """
        for turn in reversed(list(history)):
            if isinstance(turn, dict):
                value = turn.get("user_input") or turn.get("text") or turn.get("content")
                if value:
                    return str(value)
                continue
            value = (
                getattr(turn, "user_input", None)
                or getattr(turn, "text", None)
                or getattr(turn, "content", None)
            )
            if value:
                return str(value)
        return ""
