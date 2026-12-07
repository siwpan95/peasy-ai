"""ICL 示例选择：从示例池里挑 k 条放进 prompt（P0-3，2026-12-07）。

为什么单独成模块而不是塞进 recall：
- `memory/recall.py` 选的是「记忆片段」，权重是相关性 + 时近性 + 重要性；
- 示例选择没有「时近性」概念，但多了「多样性」要求——同质示例会形成回音室，
  模型只学会一个子任务的写法。

两种模式：
  knn  纯相关性 top-k（arXiv:2101.06804 的做法，简单稳定）
  mmr  最大边际相关性：相关性 - λ × 与已选示例的最大相似度（防回音室）

示例数越少，选例质量越关键；给到十几条时随机也能蒙到覆盖面。默认 k=3。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..knowledge.text import tokens


def _tokens(text: str) -> set:
    return set(tokens(text or ""))


def relevance(query: str, text: str) -> float:
    """query 的 token 有多少出现在 text 里。"""
    want = _tokens(query)
    if not want:
        return 0.0
    have = _tokens(text)
    return len(want & have) / len(want)


def similarity(a: str, b: str) -> float:
    """两个示例文本的 Jaccard 相似度。"""
    left, right = _tokens(a), _tokens(b)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _payload(item: Any) -> str:
    """取示例里用于匹配的文本：优先 user/input，其次整条的字符串化。"""
    if isinstance(item, dict):
        for key in ("user", "input", "q"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return " ".join(str(value) for value in item.values() if isinstance(value, str))
    if isinstance(item, (tuple, list)) and item:
        return str(item[0])
    return str(item)


def select(
    query: str,
    pool: Sequence[Any],
    k: int = 3,
    *,
    mode: str = "knn",
    diversity: float = 0.5,
) -> List[Any]:
    """从 pool 里选 k 条最合适的示例；pool 为空或 k<=0 时返回空列表。

    ``mode="mmr"`` 时用相关性减去与已选集合的最大相似度（乘 diversity），
    避免选出四条同一模板换皮的示例。
    """
    if not pool or k <= 0:
        return []
    limit = min(int(k), len(pool))
    remaining = list(range(len(pool)))
    chosen: List[int] = []

    while remaining and len(chosen) < limit:
        best_index: Optional[int] = None
        best_score = float("-inf")
        for index in remaining:
            text = _payload(pool[index])
            base = relevance(query, text)
            if mode == "mmr" and chosen:
                overlap = max(similarity(text, _payload(pool[item])) for item in chosen)
                base -= diversity * overlap
            if base > best_score:
                best_score = base
                best_index = index
        if best_index is None:
            break
        chosen.append(best_index)
        remaining.remove(best_index)

    return [pool[index] for index in chosen]


def stats(examples: Sequence[Any]) -> Dict[str, Any]:
    """示例池的粗体检：条数、平均长度、同质化程度（平均两两相似度）。"""
    if not examples:
        return {"count": 0, "mean_chars": 0, "mean_similarity": 0.0}
    texts = [_payload(item) for item in examples]
    pairs = 0
    total = 0.0
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            total += similarity(texts[i], texts[j])
            pairs += 1
    return {
        "count": len(examples),
        "mean_chars": round(sum(len(text) for text in texts) / len(texts), 1),
        "mean_similarity": round(total / pairs, 4) if pairs else 0.0,
    }


__all__ = ["relevance", "select", "similarity", "stats"]
