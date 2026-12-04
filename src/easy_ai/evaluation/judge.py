"""judge：把自由文本输出映射成标签，或者判断输出是否合格。

两种 judge：
- ``ContainsJudge``：期望答案作为子串出现即算通过（确定、可解释，适合事实题）；
- ``KeywordJudge``：正/负关键词计数，适合「风格/质量」这类没有标准答案的题。

模型 judge 留出 ``CallableJudge`` 接口，但不在这里接模型——那要一套提示词与
成本控制，等有评测集与回归门之后再上，避免先造一个没人校准的裁判。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .dataset import EvalCase


@dataclass
class JudgeVerdict:
    label: str  # good / bad
    score: float
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "score": round(self.score, 4), "reason": self.reason}


class Judge:
    name = "base"

    def judge(self, case: EvalCase, output: str) -> JudgeVerdict:  # pragma: no cover - 抽象
        raise NotImplementedError


class ContainsJudge(Judge):
    name = "contains"

    def __init__(self, *, min_chars: int = 1) -> None:
        self.min_chars = int(min_chars)

    def judge(self, case: EvalCase, output: str) -> JudgeVerdict:
        text = str(output or "").strip()
        if len(text) < self.min_chars:
            return JudgeVerdict("bad", 0.0, "输出过短")
        if not case.expected:
            return JudgeVerdict("good", 1.0, "无期望答案，按非空计通过")
        hit = case.expected.strip() in text
        return JudgeVerdict("good" if hit else "bad", 1.0 if hit else 0.0, "命中期望答案" if hit else "未命中期望答案")


class KeywordJudge(Judge):
    name = "keyword"

    def __init__(self, good: Sequence[str], bad: Sequence[str] = (), *, min_chars: int = 1) -> None:
        self.good = [item for item in good if item]
        self.bad = [item for item in bad if item]
        self.min_chars = int(min_chars)

    def judge(self, case: EvalCase, output: str) -> JudgeVerdict:
        text = str(output or "")
        if len(text.strip()) < self.min_chars:
            return JudgeVerdict("bad", 0.0, "输出过短")
        positive = sum(1 for word in self.good if word in text)
        negative = sum(1 for word in self.bad if word in text)
        total = positive + negative
        score = 1.0 if total == 0 else positive / total
        return JudgeVerdict(
            "good" if score >= 0.5 else "bad",
            score,
            f"正关键词 {positive} / 负关键词 {negative}",
        )


class CallableJudge(Judge):
    """外部注入的判定函数：``fn(case, output) -> bool | JudgeVerdict``。"""

    name = "callable"

    def __init__(self, fn: Callable[[EvalCase, str], Any]) -> None:
        self.fn = fn

    def judge(self, case: EvalCase, output: str) -> JudgeVerdict:
        value = self.fn(case, output)
        if isinstance(value, JudgeVerdict):
            return value
        return JudgeVerdict("good" if value else "bad", 1.0 if value else 0.0, "")


# ----------------------------------------------------------------------
def agreement(judge_labels: Sequence[str], human_labels: Sequence[str]) -> float:
    """一致率；长度不一致时按较短的那段算，并在调用方记录样本数。"""
    size = min(len(judge_labels), len(human_labels))
    if size == 0:
        return 0.0
    hits = sum(1 for index in range(size) if judge_labels[index] == human_labels[index])
    return round(hits / size, 4)


def cohen_kappa(judge_labels: Sequence[str], human_labels: Sequence[str]) -> float:
    """kappa：扣除随机一致后的真实一致度。"""
    size = min(len(judge_labels), len(human_labels))
    if size == 0:
        return 0.0
    labels = sorted(set(judge_labels[:size]) | set(human_labels[:size]))
    observed = agreement(judge_labels, human_labels)
    expected = 0.0
    for label in labels:
        p_judge = sum(1 for item in judge_labels[:size] if item == label) / size
        p_human = sum(1 for item in human_labels[:size] if item == label) / size
        expected += p_judge * p_human
    if expected >= 1.0:
        return 0.0
    return round((observed - expected) / (1 - expected), 4)


__all__ = ["CallableJudge", "ContainsJudge", "Judge", "JudgeVerdict", "KeywordJudge", "agreement", "cohen_kappa"]
