"""记忆召回与上下文注入（P1-3，2026-12-06）。

报告口径（《AI能力缺口评估与改造路线》P1-3）：
现有五层存储完备，但 `AICore` 只做 `memory.get` 精确键匹配——**存了但没进 prompt**。
本模块把「存储层」接到「决策层」：

三轮召回评分（依 LongMemEval 结论与生产实践）：
  1. **相关性**：查询词与条目 text 的 token 覆盖率（子串 + 字重叠，零依赖）；
  2. **时近性**：按 created_at 指数衰减（半衰期可配，默认 7 天）；
  3. **重要性**：MemoryItem.confidence（既有字段）+ pin 加权。

注入纪律（报告要求）：
- 同时注入 **1–2 条原始片段** 与 **1 条提炼摘要**（只给摘要会丢细节，只给原文会爆上下文）；
- `memory_hits` 写入 trace/返回值，供消融测试（开/关记忆的准确率差 ≥10pp 才算生效）；
- 召回为空时明确返回 [] 而不是伪造内容。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class RecallHit:
    text: str
    score: float
    kind: str = ""
    created_at: str = ""
    relevance: float = 0.0
    recency: float = 0.0
    importance: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text, "score": round(self.score, 4), "kind": self.kind,
            "relevance": round(self.relevance, 4), "recency": round(self.recency, 4),
            "importance": round(self.importance, 4),
        }


def _tokens(text: str) -> set[str]:
    """中英混排的粗粒度 token：连续汉字取 2-gram，连续字母数字取整词。"""
    out: set[str] = set()
    buf_cjk: list[str] = []
    buf_ascii: list[str] = []
    for ch in str(text):
        if "\u4e00" <= ch <= "\u9fff":
            if buf_ascii:
                out.add("".join(buf_ascii).lower()); buf_ascii = []
            buf_cjk.append(ch)
            if len(buf_cjk) >= 2:
                out.add("".join(buf_cjk[-2:]))
        elif ch.isalnum():
            if buf_cjk:
                buf_cjk = []
            buf_ascii.append(ch)
        else:
            if buf_ascii:
                out.add("".join(buf_ascii).lower()); buf_ascii = []
            buf_cjk = []
    if buf_ascii:
        out.add("".join(buf_ascii).lower())
    return out


def _parse_ts(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def recall(
    items: Sequence[Any],
    query: str,
    *,
    limit: int = 5,
    half_life_days: float = 7.0,
    now: Optional[datetime] = None,
    w_relevance: float = 0.6,
    w_recency: float = 0.25,
    w_importance: float = 0.15,
) -> List[RecallHit]:
    """三因子召回。items 为 MemoryItem 或带 text/confidence/created_at 的对象。"""
    if not items:
        return []
    query_tokens = _tokens(query)
    current = now or datetime.now(timezone.utc)
    hits: List[RecallHit] = []
    for item in items:
        text = str(getattr(item, "text", "") or "")
        if not text.strip():
            continue
        item_tokens = _tokens(text)
        relevance = (len(query_tokens & item_tokens) / len(query_tokens)) if query_tokens else 0.0
        if not query_tokens:
            relevance = 0.0
        created = _parse_ts(str(getattr(item, "created_at", "") or ""))
        if created is not None:
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (current - created).total_seconds() / 86400.0)
            recency = math.pow(0.5, age_days / max(0.1, half_life_days))
        else:
            recency = 0.5  # 无时间戳按中性处理，不伪造新鲜度
        confidence = float(getattr(item, "confidence", 0.5) or 0.5)
        importance = min(1.0, confidence + (0.2 if getattr(item, "pin", False) else 0.0))
        score = w_relevance * relevance + w_recency * recency + w_importance * importance
        hits.append(RecallHit(
            text=text, score=score, kind=str(getattr(item, "kind", "") or ""),
            created_at=str(getattr(item, "created_at", "") or ""),
            relevance=relevance, recency=recency, importance=importance,
        ))
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:limit]


def build_context_block(
    hits: Sequence[RecallHit],
    *,
    raw_count: int = 2,
    summary_chars: int = 120,
) -> str:
    """把召回结果拼成 prompt 片段：1–2 条原始片段 + 1 条摘要。"""
    if not hits:
        return ""
    raws = [h.text.strip()[:200] for h in hits[:max(1, raw_count)]]
    lines = ["【相关记忆】"]
    for index, raw in enumerate(raws, 1):
        lines.append(f"{index}. {raw}")
    if len(hits) > len(raws):
        merged = "；".join(h.text.strip()[:summary_chars] for h in hits[len(raws):])
        lines.append(f"（其余相关：{merged}）")
    return "\n".join(lines)


__all__ = ["RecallHit", "recall", "build_context_block"]
