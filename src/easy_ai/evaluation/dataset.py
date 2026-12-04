"""评测数据集：jsonl 读写、字段校验、切分。

一条用例只有 ``input`` 必填；``expected`` 是人工标签。字段名兼容 ``text`` /
``question`` —— 老数据集不用改格式就能跑。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..kernel.errors import ConfigError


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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "expected": self.expected,
            "context": list(self.context),
            "tags": list(self.tags),
            "must_cite": self.must_cite,
            "max_steps": self.max_steps,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], index: int = 0) -> "EvalCase":
        text = data.get("input")
        if text is None:
            text = data.get("text", data.get("question", ""))
        case_id = str(data.get("id") or f"case-{index + 1}")
        return cls(
            id=case_id,
            input=str(text),
            expected=str(data.get("expected", data.get("label", "")) or ""),
            context=[str(item) for item in (data.get("context") or [])],
            tags=[str(item) for item in (data.get("tags") or [])],
            must_cite=bool(data.get("must_cite", False)),
            max_steps=int(data.get("max_steps", 8) or 8),
            metadata=dict(data.get("metadata") or {}),
        )


def load_cases(path: str | Path) -> List[EvalCase]:
    target = Path(path).expanduser()
    if not target.is_file():
        raise ConfigError(f"评测集不存在：{target}")
    cases: List[EvalCase] = []
    for index, line in enumerate(target.read_text(encoding="utf-8").splitlines()):
        text = line.strip()
        if not text or text.startswith("//"):
            continue
        try:
            payload = json.loads(text)
        except ValueError as exc:
            raise ConfigError(f"{target.name} 第 {index + 1} 行不是合法 JSON：{exc}") from exc
        if not isinstance(payload, dict):
            raise ConfigError(f"{target.name} 第 {index + 1} 行必须是对象")
        cases.append(EvalCase.from_dict(payload, index))
    if not cases:
        raise ConfigError(f"评测集为空：{target}")
    return cases


def validate_cases(cases: Sequence[EvalCase]) -> List[str]:
    problems: List[str] = []
    seen = set()
    for case in cases:
        if not case.input.strip():
            problems.append(f"{case.id}: input 为空")
        if case.id in seen:
            problems.append(f"{case.id}: id 重复")
        seen.add(case.id)
        if case.max_steps < 1:
            problems.append(f"{case.id}: max_steps 必须 >=1")
    return problems


def split(cases: Sequence[EvalCase], ratios: Mapping[str, float] | None = None) -> Dict[str, List[EvalCase]]:
    plan = dict(ratios or {"train": 0.7, "val": 0.15, "test": 0.15})
    total = len(cases)
    if total == 0:
        return {name: [] for name in plan}
    test_size = max(1, int(total * plan.get("test", 0.15))) if total > 2 else 0
    val_size = max(1, int(total * plan.get("val", 0.15))) if total > 4 else 0
    train_size = max(0, total - test_size - val_size)
    return {
        "train": list(cases[:train_size]),
        "val": list(cases[train_size : train_size + val_size]),
        "test": list(cases[train_size + val_size :]),
    }


def to_rows(cases: Iterable[EvalCase]) -> List[Dict[str, Any]]:
    return [case.to_dict() for case in cases]


__all__ = ["EvalCase", "load_cases", "split", "to_rows", "validate_cases"]
