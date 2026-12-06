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


class CalibratedJudge(Judge):
    """金标校准层（P0-4，2026-12-06）：包装任意 judge，输出敏感性/特异性 + Rogan-Gladen 校正分。

    纪律（承接《AI能力缺口评估与改造路线》P0-4）：
    - 只在金标上计算，金标必须非同源人工标注；没有金标时 `calibrate()` 直接拒绝；
    - Rogan-Gladen 校正：真实患病率 = (观测阳性率 + 特异性 - 1) / (敏感性 + 特异性 - 1)；
      分母 ≤ 0 时不可用，返回 None 而不是造数；
    - 95% CI 用 Wilson 区间（小样本 n=16 时比正态近似可靠）。

    用法：
        j = CalibratedJudge(KeywordJudge(["好"], ["坏"]))
        report = j.calibrate(cases, human_labels)   # cases 顺序需与 human_labels 对齐
    """
    name = "calibrated"

    def __init__(self, inner: Judge) -> None:
        self.inner = inner
        self._stats: Dict[str, Any] = {}

    def judge(self, case: EvalCase, output: str) -> JudgeVerdict:
        return self.inner.judge(case, output)

    @staticmethod
    def _wilson(hits: int, n: int, z: float = 1.96) -> List[float]:
        if n == 0:
            return [0.0, 0.0]
        p = hits / n
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
        return [round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)]

    def calibrate(self, cases: Sequence[EvalCase], outputs: Sequence[str],
                  human_labels: Sequence[str]) -> Dict[str, Any]:
        """按人工标签校准；判官 label='good' 视为阳性。

        - outputs：被评测系统对每条 case 的真实输出（不是 case.expected 标准答案）；
        - human_labels：独立标注者对 outputs 的 good/bad 判定（非同源）。
        """
        n = len(cases)
        if n == 0 or not (n == len(outputs) == len(human_labels)):
            raise ValueError("CalibratedJudge 需要非空且等长的 cases / outputs / human_labels（非同源金标）")
        tp = fp = tn = fn_ = 0
        for case, output, human in zip(cases, outputs, human_labels):
            predicted = self.judge(case, output).label == "good"
            actual = human == "good"
            if predicted and actual: tp += 1
            elif predicted and not actual: fp += 1
            elif not predicted and actual: fn_ += 1
            else: tn += 1
        n_pos, n_neg = tp + fn_, tn + fp
        sensitivity = tp / n_pos if n_pos else 0.0
        specificity = tn / n_neg if n_neg else 0.0
        observed = (tp + fp) / n
        denom = sensitivity + specificity - 1
        corrected = ((observed + specificity - 1) / denom) if denom > 0 else None
        kappa = cohen_kappa(
            [self.judge(c, o).label for c, o in zip(cases, outputs)],
            list(human_labels),
        )
        # 误杀率 = good 样本里被判 bad 的比例（fn / n_pos），行业口径 ≤ 5%
        false_kill = fn_ / n_pos if n_pos else 0.0
        self._stats = {
            "n": n,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn_,
            "sensitivity": round(sensitivity, 4),
            "sensitivity_ci95": self._wilson(tp, n_pos),
            "specificity": round(specificity, 4),
            "specificity_ci95": self._wilson(tn, n_neg),
            "observed_positive": round(observed, 4),
            "rogan_gladen_corrected": round(corrected, 4) if corrected is not None else None,
            "cohen_kappa": kappa,
            "false_kill_rate": round(false_kill, 4),
            "passed": bool(
                n >= 300 and sensitivity >= 0.85 and specificity >= 0.85
                and kappa >= 0.7 and false_kill <= 0.05
            ),
            "note": "金标必须非同源人工标注（目标 300 条）；n<300 时 passed 永远为 false，防小样本假通过",
        }
        return self._stats


__all__ = [
    "CallableJudge", "CalibratedJudge", "ContainsJudge", "Judge", "JudgeVerdict",
    "KeywordJudge", "agreement", "cohen_kappa",
]
