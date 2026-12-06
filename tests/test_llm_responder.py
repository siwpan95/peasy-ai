# -*- coding: utf-8 -*-
"""阶段 1 接线测试：LLM 主链路启用 / 降级 / 历史传递（2026-12-06）。"""
import unittest

from easy_ai.ai.core import AICore, from_dict
from easy_ai.ai.llm_responder import LLMBackedResponder, LLMUnavailable, build_responder
from easy_ai.models.types import ChatResponse, Message


class _MockRouter:
    def __init__(self, reply="LLM-OK", fail=False):
        self.reply, self.fail, self.last = reply, fail, None

    def chat(self, req):
        self.last = req
        if self.fail:
            raise RuntimeError("mock down")
        return ChatResponse(message=Message(role="assistant", content=self.reply))


class TestLLMResponder(unittest.TestCase):
    def test_build_responder_default_off(self):
        ai = AICore()
        self.assertIsNone(ai.llm_responder, "features.llm 默认必须 false（1.x 兼容）")

    def test_build_responder_enabled(self):
        ai = from_dict({"features": {"llm": True}})
        self.assertIsNotNone(ai.llm_responder)

    def test_respond_uses_llm(self):
        ai = from_dict({"features": {"llm": True}})
        router = _MockRouter(reply="来自 LLM")
        ai.llm_responder = LLMBackedResponder(router=router)
        self.assertEqual(ai.respond("你好"), "来自 LLM")
        self.assertEqual(router.last.messages[-1].content, "你好")
        self.assertFalse(ai._degraded)

    def test_respond_degrades_to_rules(self):
        ai = from_dict({"features": {"llm": True}})
        ai.llm_responder = LLMBackedResponder(router=_MockRouter(fail=True))
        reply = ai.respond("你好")
        self.assertTrue(reply, "降级后规则链仍须给出回复")
        self.assertTrue(ai._degraded)

    def test_history_forwarded(self):
        ai = from_dict({"features": {"llm": True}})
        router = _MockRouter()
        ai.llm_responder = LLMBackedResponder(router=router, system_prompt="sys")
        ai.enable_session = True
        from easy_ai.ai.session import SessionManager
        ai.session = SessionManager()
        ai.session.record("s1", "上一句", "上一答")
        ai.respond("这一句", session_id="s1")
        roles = [m.role for m in router.last.messages]
        contents = [m.content for m in router.last.messages]
        self.assertIn("system", roles)
        self.assertIn("上一句", contents)
        self.assertEqual(contents[-1], "这一句")

    def test_respond_with_detail_source_llm(self):
        ai = from_dict({"features": {"llm": True}})
        ai.llm_responder = LLMBackedResponder(router=_MockRouter(reply="detail"))
        result = ai.respond_with_detail("x")
        self.assertEqual(result.reply, "detail")
        self.assertEqual(result.source, "llm")


if __name__ == "__main__":
    unittest.main()
