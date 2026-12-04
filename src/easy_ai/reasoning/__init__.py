"""推理层：规划、校验、分解、预算、反思。

P0 只提供单步规划器；ReAct / Plan-Execute 在 P5 接入编排后落地。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class PlanStep:
    action: str
    args: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""


class SingleStepPlanner:
    name = "single"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def plan(self, state: Any) -> List[PlanStep]:
        return [PlanStep(action="respond", reason="单步：直接生成回复")]


__all__ = ["PlanStep", "SingleStepPlanner"]
