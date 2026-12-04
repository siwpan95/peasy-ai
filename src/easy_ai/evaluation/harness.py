"""评测执行器：跑用例、算指标、出报告、和基线比。

回归门的口径写死在这里，别让调用方自己拼：
- ``min_accuracy``：绝对线，低于即失败；
- ``min_agreement``：judge 与人工标签的一致率，低于线说明「裁判本身不可信」，
  此时指标一律不作数（PLAN 的 0.6 就是这条）；
- ``max_drop``：相对基线允许的最大跌幅，默认 0（不许退步）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .dataset import EvalCase
from .judge import Judge, JudgeVerdict, agreement
from . import metrics as metrics_mod

Runner = Callable[[EvalCase], Any]


@dataclass
class CaseResult:
    id: str
    input: str
    expected: str = ""
    predicted: str = ""
    output: str = ""
    confidence: Optional[float] = None
    ok: bool = False
    error: str = ""
    latency_ms: float = 0.0
    judge: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "expected": self.expected,
            "predicted": self.predicted,
            "output": self.output,
            "confidence": self.confidence,
            "ok": self.ok,
            "error": self.error,
            "latency_ms": round(self.latency_ms, 3),
            "judge": dict(self.judge) if self.judge else None,
        }


@dataclass
class EvalReport:
    name: str
    started_at: float = field(default_factory=time.time)
    results: List[CaseResult] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    judge_agreement: Optional[float] = None
    gates: List[Dict[str, Any]] = field(default_factory=list)

    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "started_at": self.started_at,
            "samples": len(self.results),
            "metrics": dict(self.metrics),
            "judge_agreement": self.judge_agreement,
            "gates": list(self.gates),
            "failures": [item.id for item in self.results if item.error],
            "results": [item.to_dict() for item in self.results],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalReport":
        results = [
            CaseResult(
                id=str(item.get("id")),
                input=str(item.get("input", "")),
                expected=str(item.get("expected", "")),
                predicted=str(item.get("predicted", "")),
                output=str(item.get("output", "")),
                confidence=item.get("confidence"),
                ok=bool(item.get("ok")),
                error=str(item.get("error", "")),
                latency_ms=float(item.get("latency_ms", 0) or 0),
                judge=item.get("judge"),
            )
            for item in (data.get("results") or [])
        ]
        return cls(
            name=str(data.get("name") or "eval"),
            started_at=float(data.get("started_at") or 0),
            results=results,
            metrics=dict(data.get("metrics") or {}),
            judge_agreement=data.get("judge_agreement"),
            gates=list(data.get("gates") or []),
        )

    # ------------------------------------------------------------------
    def gate(
        self,
        *,
        min_accuracy: Optional[float] = None,
        min_agreement: Optional[float] = None,
        max_drop: float = 0.0,
        baseline: Optional["EvalReport"] = None,
    ) -> Dict[str, Any]:
        failures: List[str] = []
        checks: List[Dict[str, Any]] = []

        accuracy = float((self.metrics or {}).get("accuracy", 0.0))
        if min_accuracy is not None:
            ok = accuracy >= float(min_accuracy)
            checks.append({"check": "min_accuracy", "ok": ok, "value": accuracy, "threshold": min_accuracy})
            if not ok:
                failures.append(f"准确率 {accuracy} 低于线 {min_accuracy}")

        if min_agreement is not None:
            value = self.judge_agreement
            ok = value is not None and float(value) >= float(min_agreement)
            checks.append(
                {"check": "min_agreement", "ok": ok, "value": value, "threshold": min_agreement}
            )
            if not ok:
                failures.append(f"judge 一致率 {value} 低于线 {min_agreement}，指标不可作门禁")

        if baseline is not None:
            base = float((baseline.metrics or {}).get("accuracy", 0.0))
            drop = round(base - accuracy, 4)
            ok = drop <= float(max_drop)
            checks.append({"check": "regression", "ok": ok, "value": drop, "threshold": max_drop, "baseline": base})
            if not ok:
                failures.append(f"较基线下跌 {drop}（允许 {max_drop}）")

        result = {"ok": not failures, "checks": checks, "failures": failures}
        self.gates = checks
        return result


class Harness:
    def __init__(self, runner: Runner, *, judge: Optional[Judge] = None) -> None:
        self.runner = runner
        self.judge = judge

    # ------------------------------------------------------------------
    def run(
        self,
        cases: Sequence[EvalCase],
        *,
        name: str = "eval",
        human_labels: Optional[Sequence[str]] = None,
    ) -> EvalReport:
        results: List[CaseResult] = []
        judge_labels: List[str] = []

        for case in cases:
            started = time.perf_counter()
            try:
                raw = self.runner(case)
            except Exception as exc:  # 单条失败不该中断整轮评测
                results.append(
                    CaseResult(
                        id=case.id, input=case.input, expected=case.expected,
                        error=str(exc), latency_ms=(time.perf_counter() - started) * 1000,
                    )
                )
                continue

            payload = raw if isinstance(raw, Mapping) else {"output": str(raw)}
            output = str(payload.get("output", ""))
            predicted = str(payload.get("label") or payload.get("predicted") or "")
            verdict: Optional[JudgeVerdict] = None
            if not predicted and self.judge is not None:
                verdict = self.judge.judge(case, output)
                predicted = verdict.label

            confidence = payload.get("confidence")
            result = CaseResult(
                id=case.id,
                input=case.input,
                expected=case.expected,
                predicted=predicted,
                output=output,
                confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
                ok=(predicted == case.expected) if case.expected else True,
                latency_ms=(time.perf_counter() - started) * 1000,
                judge=verdict.to_dict() if verdict else None,
            )
            results.append(result)
            if verdict is not None:
                judge_labels.append(verdict.label)

        pairs = [(item.expected, item.predicted) for item in results if item.expected]
        confidences = [item.confidence for item in results if item.expected]
        metrics = metrics_mod.summarize(
            pairs,
            confidences=[value for value in confidences if value is not None]
            if all(value is not None for value in confidences) and confidences
            else None,
        )
        metrics["errors"] = sum(1 for item in results if item.error)
        metrics["latency_p95_ms"] = _p95([item.latency_ms for item in results])

        report = EvalReport(name=name, results=results, metrics=metrics)
        if judge_labels and human_labels:
            report.judge_agreement = agreement(judge_labels, human_labels)
        return report


# ----------------------------------------------------------------------
def quality_runner(service: Any) -> Runner:
    """把 ``QualityService.classify`` 包成 runner。"""

    def run(case: EvalCase) -> Dict[str, Any]:
        result = service.classify(case.input)
        return {"label": result.get("label", ""), "confidence": result.get("confidence", 0.0), "output": case.input}

    return run


def compare(baseline: EvalReport, candidate: EvalReport, *, max_drop: float = 0.0) -> Dict[str, Any]:
    base = dict(baseline.metrics or {})
    cand = dict(candidate.metrics or {})
    keys = sorted(set(base) | set(cand))
    deltas: Dict[str, Any] = {}
    for key in keys:
        old, new = base.get(key), cand.get(key)
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            deltas[key] = {"baseline": old, "candidate": new, "delta": round(float(new) - float(old), 4)}
    accuracy_drop = round(float(base.get("accuracy", 0.0)) - float(cand.get("accuracy", 0.0)), 4)
    return {
        "ok": accuracy_drop <= float(max_drop),
        "accuracy_drop": accuracy_drop,
        "deltas": deltas,
        "baseline": {"name": baseline.name, "samples": len(baseline.results)},
        "candidate": {"name": candidate.name, "samples": len(candidate.results)},
    }


def _p95(values: Iterable[float]) -> float:
    data = sorted(float(item) for item in values)
    if not data:
        return 0.0
    index = max(0, int(round(0.95 * len(data))) - 1)
    return round(data[min(index, len(data) - 1)], 3)


__all__ = ["CaseResult", "EvalReport", "Harness", "Runner", "compare", "quality_runner"]
