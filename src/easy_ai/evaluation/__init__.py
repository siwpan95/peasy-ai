"""评测层：数据集、指标、judge、harness、报告、回放。

用法（CLI 同款）：

    from easy_ai.evaluation import Harness, quality_runner, load_cases
    harness = Harness(quality_runner(quality_service), judge=None)
    report = harness.run(load_cases("eval/cases.jsonl"), name="quality")
    print(harness_gate := report.gate(min_accuracy=0.8, baseline=baseline))
"""
from __future__ import annotations

from .dataset import EvalCase, load_cases, split, to_rows, validate_cases
from .harness import CaseResult, EvalReport, Harness, compare, quality_runner
from .judge import (
    CallableJudge,
    ContainsJudge,
    Judge,
    JudgeVerdict,
    KeywordJudge,
    agreement,
    cohen_kappa,
)
from .metrics import accuracy, confusion, ece, macro_f1, precision_recall_f1, summarize
from .report import load, render_markdown, save
from .replay import compare_files, load_predictions, replay

__all__ = [
    "CallableJudge",
    "CaseResult",
    "ContainsJudge",
    "EvalCase",
    "EvalReport",
    "Harness",
    "Judge",
    "JudgeVerdict",
    "KeywordJudge",
    "accuracy",
    "agreement",
    "cohen_kappa",
    "compare",
    "compare_files",
    "confusion",
    "ece",
    "load",
    "load_cases",
    "load_predictions",
    "macro_f1",
    "precision_recall_f1",
    "quality_runner",
    "render_markdown",
    "replay",
    "save",
    "split",
    "summarize",
    "to_rows",
    "validate_cases",
]
