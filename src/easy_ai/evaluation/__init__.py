"""评测层：数据集、指标、judge、harness、报告、回放。

P0 只提供数据集条目结构；指标与回归门在 P6 落地。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class EvalCase:
    id: str
    input: str
    expected: str = ""
    context: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    must_cite: bool = False
    max_steps: int = 8
    metadata: Dict[str, Any] = field(default_factory=dict)


__all__ = ["EvalCase"]
