"""回放：拿已有预测/轨迹重算指标，不重跑模型。

场景：指标口径改了、想对比两次运行、或者线上出了 badcase 想复算。
输入两种：
- 报告 JSON（``EvalReport.to_dict``）；
- 预测文件（jsonl，每行 ``{"id": ..., "label": ...}``）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..kernel.errors import ConfigError
from .dataset import EvalCase
from .harness import CaseResult, EvalReport, compare
from . import metrics as metrics_mod
from .report import load as load_report


def load_predictions(path: str | Path) -> Dict[str, Dict[str, Any]]:
    target = Path(path).expanduser()
    if not target.is_file():
        raise ConfigError(f"预测文件不存在：{target}")
    predictions: Dict[str, Dict[str, Any]] = {}
    for index, line in enumerate(target.read_text(encoding="utf-8").splitlines()):
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except ValueError as exc:
            raise ConfigError(f"{target.name} 第 {index + 1} 行不是 JSON：{exc}") from exc
        if not isinstance(row, dict) or not row.get("id"):
            raise ConfigError(f"{target.name} 第 {index + 1} 行缺少 id")
        predictions[str(row["id"])] = dict(row)
    return predictions


def replay(
    cases: Sequence[EvalCase],
    predictions: Mapping[str, Mapping[str, Any]],
    *,
    name: str = "replay",
) -> EvalReport:
    results: List[CaseResult] = []
    for case in cases:
        row = dict(predictions.get(case.id) or {})
        predicted = str(row.get("label") or row.get("predicted") or "")
        results.append(
            CaseResult(
                id=case.id,
                input=case.input,
                expected=case.expected,
                predicted=predicted,
                output=str(row.get("output", "")),
                confidence=row.get("confidence"),
                ok=(predicted == case.expected) if case.expected else True,
                error=str(row.get("error", "")),
            )
        )
    pairs = [(item.expected, item.predicted) for item in results if item.expected]
    confidences = [item.confidence for item in results if item.expected]
    usable = bool(confidences) and all(isinstance(value, (int, float)) for value in confidences)
    report = EvalReport(name=name, results=results)
    report.metrics = metrics_mod.summarize(
        pairs, confidences=[float(value) for value in confidences] if usable else None
    )
    return report


def compare_files(baseline_path: str | Path, candidate_path: str | Path, *, max_drop: float = 0.0) -> Dict[str, Any]:
    baseline = load_report(baseline_path)
    candidate = load_report(candidate_path)
    return compare(baseline, candidate, max_drop=max_drop)


__all__ = ["compare_files", "load_predictions", "replay"]
