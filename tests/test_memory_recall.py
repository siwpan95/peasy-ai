# -*- coding: utf-8 -*-
"""P1-3 测试：记忆三因子召回与注入（2026-12-06）。"""
import unittest
from datetime import datetime, timedelta, timezone

from easy_ai.memory.recall import build_context_block, recall


class _Item:
    def __init__(self, text, confidence=0.6, created_at="", pin=False):
        self.text, self.confidence, self.created_at, self.pin = text, confidence, created_at, pin


class TestRecall(unittest.TestCase):
    def test_relevance_dominates(self):
        now = datetime.now(timezone.utc)
        items = [
            _Item("写作计划与人物设定", 0.6, now.isoformat()),
            _Item("今天天气不错", 0.6, now.isoformat()),
        ]
        hits = recall(items, "人物设定", now=now)
        self.assertEqual(hits[0].text, "写作计划与人物设定")
        self.assertGreater(hits[0].relevance, hits[1].relevance)

    def test_recency_decay(self):
        now = datetime.now(timezone.utc)
        fresh = _Item("同样内容", 0.6, now.isoformat())
        old = _Item("同样内容", 0.6, (now - timedelta(days=30)).isoformat())
        hits = recall([fresh, old], "同样内容", now=now, half_life_days=7)
        self.assertGreater(hits[0].recency, hits[1].recency)
        self.assertLess(hits[1].recency, 0.1)

    def test_importance_pin(self):
        now = datetime.now(timezone.utc)
        pinned = _Item("重要设定：主角姓林", 0.6, now.isoformat(), pin=True)
        plain = _Item("重要设定：配角姓陈", 0.6, now.isoformat(), pin=False)
        hits = recall([pinned, plain], "重要设定", now=now)
        self.assertGreater(hits[0].importance, hits[1].importance)

    def test_empty_returns_empty(self):
        self.assertEqual(recall([], "x"), [])
        self.assertEqual(build_context_block([]), "")

    def test_context_block_has_raw_and_summary(self):
        now = datetime.now(timezone.utc)
        items = [_Item(f"记忆{i}：人物设定细节{i}", 0.9, now.isoformat()) for i in range(4)]
        hits = recall(items, "人物设定", now=now, limit=4)
        block = build_context_block(hits, raw_count=2)
        self.assertIn("【相关记忆】", block)
        self.assertIn("1.", block)
        self.assertIn("其余相关", block, "超过 raw_count 的应并入摘要行")


if __name__ == "__main__":
    unittest.main()
