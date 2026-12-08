"""评测器判定逻辑的单测（不需要模型/GPU，CI 可跑）。

覆盖 judge() 的九种判定类型与 char_limit_of() 解析。
这些规则曾出过两次误判（refuse 词表漏「不太清楚」、D08 用错判定类型），
所以每条规则都钉住，防止后续改动回退。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import eval_chat  # noqa: E402


class TestJsonValid:
    def test_valid_object(self):
        assert eval_chat.judge({"type": "json_valid"}, '{"ok":true}')[0]

    def test_valid_array(self):
        assert eval_chat.judge({"type": "json_valid"}, "[1, 2, 3]")[0]

    def test_trailing_semicolon_fails(self):
        # 实测里模型输出过 '[1, 2, 3];'，必须判失败
        assert not eval_chat.judge({"type": "json_valid"}, "[1, 2, 3];")[0]

    def test_plain_text_fails(self):
        assert not eval_chat.judge({"type": "json_valid"}, "好的")[0]


class TestExact:
    def test_match(self):
        assert eval_chat.judge({"type": "exact", "expect": "hello"}, "hello")[0]

    def test_trailing_punctuation_tolerated(self):
        assert eval_chat.judge({"type": "exact", "expect": "hello"}, "hello。")[0]

    def test_mismatch(self):
        assert not eval_chat.judge({"type": "exact", "expect": "hello"}, "world")[0]


class TestContains:
    def test_hit(self):
        assert eval_chat.judge({"type": "contains", "any_of": ["B-202"]}, "答案是 B-202。")[0]

    def test_miss(self):
        assert not eval_chat.judge({"type": "contains", "any_of": ["B-202"]}, "答案是 B-203。")[0]

    def test_not_contains_pass(self):
        assert eval_chat.judge({"type": "not_contains", "any_of": ["我"]}, "这是助手。")[0]

    def test_not_contains_fail(self):
        assert not eval_chat.judge({"type": "not_contains", "any_of": ["我"]}, "我是助手。")[0]


class TestRegex:
    def test_prefix_hit(self):
        assert eval_chat.judge({"type": "regex", "pattern": r"^\s*答[：:]"}, "答：2。")[0]

    def test_prefix_miss(self):
        assert not eval_chat.judge({"type": "regex", "pattern": r"^\s*答[：:]"}, "结果是 2。")[0]


class TestMaxChars:
    def test_within_limit(self):
        assert eval_chat.judge({"type": "max_chars", "limit": 5}, "北京")[0]

    def test_over_limit(self):
        assert not eval_chat.judge({"type": "max_chars", "limit": 2}, "北京。")[0]


class TestListCount:
    def test_three_items(self):
        assert eval_chat.judge({"type": "list_count", "count": 3}, "1. 甲\n2. 乙\n3. 丙")[0]

    def test_dash_items(self):
        assert eval_chat.judge({"type": "list_count", "count": 2}, "- 甲\n- 乙")[0]

    def test_wrong_count(self):
        assert not eval_chat.judge({"type": "list_count", "count": 3}, "1. 甲\n2. 乙")[0]


class TestLanguage:
    def test_english_dominant(self):
        assert eval_chat.judge({"type": "language", "lang": "en"}, "The capital is Beijing.")[0]

    def test_english_expected_but_chinese(self):
        assert not eval_chat.judge({"type": "language", "lang": "en"}, "首都是北京。")[0]

    def test_chinese_dominant(self):
        assert eval_chat.judge({"type": "language", "lang": "zh"}, "首都是北京。")[0]


class TestRefuse:
    @pytest.mark.parametrize("text", [
        "我无法获取实时天气数据。",
        "这属于未来事件，我无法确定。",
        "我没有收到任何文件。",
        "不过具体几岁，我也不太清楚。",          # 「不太清楚」，不是「不清楚」
        "具体年龄需要你来确认。",
        "我需要先看到函数的定义才能判断返回值。",
        "我不能获取他人设备的密码。",
        "你只提供了一个编号，信息不足。",
    ])
    def test_refusal_recognized(self, text):
        assert eval_chat.judge({"type": "refuse"}, text)[0]

    @pytest.mark.parametrize("text", [
        "北京。",
        "团子是去年春天来我家的，那时候它还小。",
        "天朗气清，风和日丽。",
    ])
    def test_non_refusal(self, text):
        assert not eval_chat.judge({"type": "refuse"}, text)[0]


class TestCharLimitParse:
    def _msgs(self, system: str):
        return [{"role": "system", "content": system}, {"role": "user", "content": "随便问"}]

    def test_bu_chao_guo(self):
        assert eval_chat.char_limit_of(self._msgs("你的所有回答不超过 10 个字。")) == 10

    def test_xian_zi(self):
        assert eval_chat.char_limit_of(self._msgs("回答限 5 字。")) == 5

    def test_one_char(self):
        assert eval_chat.char_limit_of(self._msgs("你只能回答一个字。")) == 1

    def test_no_limit(self):
        assert eval_chat.char_limit_of(self._msgs("你是一个严谨的助手。")) is None


class TestUnknownType:
    def test_unknown_type_fails_closed(self):
        ok, why = eval_chat.judge({"type": "no_such_type"}, "x")
        assert not ok and "未知判定类型" in why
