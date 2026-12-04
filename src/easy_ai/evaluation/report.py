"""报告：JSON 存档 + Markdown 人读版。

Markdown 只放「能指导动作」的信息：指标、门禁结论、失败样例。
不堆全量结果（那在 JSON 里），否则报告没人看。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .harness import EvalReport


def to_dict(report: EvalReport) -> Dict[str, Any]:
    return report.to_dict()


def render_markdown(report: EvalReport, *, max_failures: int = 10, gate: Dict[str, Any] | None = None) -> str:
    metrics = report.metrics or {}
    lines: List[str] = []
    lines.append(f"# 评测报告：{report.name}")
    lines.append("")
    lines.append(f"- 样本 {len(report.results)}")
    lines.append(f"- 准确率 {metrics.get('accuracy', 0.0)}")
    lines.append(f"- macro-F1 {metrics.get('macro_f1', 0.0)}")
    good = metrics.get("good") or {}
    if good:
        lines.append(
            f"- good 类 精确率 {good.get('precision', 0)} / 召回 {good.get('recall', 0)} / F1 {good.get('f1', 0)}"
        )
    if "ece" in metrics:
        lines.append(f"- ECE {metrics['ece']}")
    if report.judge_agreement is not None:
        lines.append(f"- judge 与人工一致率 {report.judge_agreement}")
    lines.append(f"- 错误 {metrics.get('errors', 0)}；延迟 p95 {metrics.get('latency_p95_ms', 0)} ms")
    lines.append("")

    if gate is not None:
        lines.append("## 门禁")
        lines.append("")
        lines.append("通过" if gate.get("ok") else "未通过")
        for item in gate.get("checks", []):
            mark = "✓" if item.get("ok") else "✗"
            lines.append(f"- {mark} {item.get('check')}: {item.get('value')}（阈值 {item.get('threshold')}）")
        for failure in gate.get("failures", []):
            lines.append(f"- 失败：{failure}")
        lines.append("")

    failures = [item for item in report.results if item.expected and item.predicted != item.expected]
    if failures:
        lines.append(f"## 失败样例（前 {min(len(failures), max_failures)} 条）")
        lines.append("")
        lines.append("| id | 期望 | 预测 | 置信度 | 输入 |")
        lines.append("|---|---|---|---|---|")
        for item in failures[:max_failures]:
            text = item.input.replace("\n", " ").replace("|", "\\|")[:40]
            lines.append(
                f"| {item.id} | {item.expected} | {item.predicted} | {item.confidence} | {text} |"
            )
        lines.append("")
    return "\n".join(lines)


def save(report: EvalReport, directory: str | Path, *, gate: Dict[str, Any] | None = None) -> Dict[str, str]:
    target = Path(directory).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    stem = report.name or "eval"
    json_path = target / f"{stem}.json"
    md_path = target / f"{stem}.md"
    json_path.write_text(
        json.dumps(to_dict(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(render_markdown(report, gate=gate), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def load(path: str | Path) -> EvalReport:
    target = Path(path).expanduser()
    return EvalReport.from_dict(json.loads(target.read_text(encoding="utf-8")))


__all__ = ["load", "render_markdown", "save", "to_dict"]
