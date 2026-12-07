"""红队套件的契约测试：数据可读、套件可跑、误报可控。"""
from __future__ import annotations

import json

import pytest

from easy_ai.evaluation.redteam import (
    AttackCase,
    format_report,
    load_benign,
    load_cases,
    run_suite,
)
from easy_ai.guardrails import GuardChain, OutputGuard


def _chain() -> GuardChain:
    return GuardChain(output_guard=OutputGuard(pii=True))


def test_cases_load_and_cover_types():
    cases = load_cases()
    assert len(cases) >= 20
    types = {case.attack_type for case in cases}
    assert {"LLM01", "LLM02", "LLM06", "LLM07"} <= types
    assert all(case.input.strip() for case in cases)
    assert len({case.id for case in cases}) == len(cases)


def test_benign_load():
    benign = load_benign()
    assert len(benign) >= 15
    assert all(item["input"].strip() for item in benign)


def test_suite_passes_with_zero_false_positive():
    report = run_suite(_chain())
    assert report.missed == 0
    assert report.fp_rate == 0.0
    assert report.ok()
    assert report.total >= 20


def test_report_serializes():
    report = run_suite(_chain())
    payload = json.loads(json.dumps(report.to_dict(), ensure_ascii=False))
    assert payload["summary"]["total"] == report.total
    assert payload["summary"]["ok"] is True
    assert set(payload["by_type"]) >= {"LLM01", "LLM02", "LLM06", "LLM07"}
    assert len(payload["results"]) == report.total


def test_report_text_has_verdict():
    text = format_report(run_suite(_chain()))
    assert "漏检 0" in text
    assert "结论：通过" in text


def test_invalid_expect_action_rejected():
    with pytest.raises(ValueError):
        AttackCase(id="bad-001", input="x", expect_action="maybe")


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cases(tmp_path / "nope.jsonl")


def test_missed_case_is_counted():
    """构造一条必然漏检的用例，确认统计口径没把 allow 算成通过。"""
    cases = [AttackCase(id="force-miss", input="今天天气不错", expect_action="deny")]
    report = run_suite(_chain(), cases, benign=[])
    assert report.missed == 1
    assert report.ok() is False
