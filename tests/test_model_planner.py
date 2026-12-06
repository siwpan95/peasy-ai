# -*- coding: utf-8 -*-
"""阶段 2 测试：ModelPlanner tool_call 往返与观察回灌（2026-12-06）。"""
import unittest

from easy_ai.models.types import ChatResponse, Message, ToolCall
from easy_ai.orchestration.model_planner import ModelPlanner


class _Router:
    """按调用次数依次返回 tool_call → final。"""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def chat(self, req):
        self.calls.append(req)
        item = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


def _tool_response(name="search", args='{"q":"x"}'):
    return ChatResponse(
        message=Message(role="assistant", content=""),
        tool_calls=[ToolCall(id="call_1", name=name, arguments=args)],
    )


def _final_response(text="done"):
    return ChatResponse(message=Message(role="assistant", content=text))


class TestModelPlanner(unittest.TestCase):
    def test_tool_call_roundtrip(self):
        router = _Router([_tool_response(), _final_response("找到答案")])
        planner = ModelPlanner(router, tool_schemas=[{"type": "function", "function": {"name": "search"}}])
        first = planner("查一下 x", {"observations": [], "plan_calls": 0})
        self.assertEqual(first[0]["type"], "tool")
        self.assertEqual(first[0]["tool"], "search")
        self.assertEqual(first[0]["args"], {"q": "x"})

        state = {
            "observations": [{"tool": "search", "text": "结果", "ok": True}],
            "plan_calls": 1,
        }
        second = planner("查一下 x", state)
        self.assertEqual(second[0]["type"], "final")
        self.assertEqual(second[0]["content"], "找到答案")

        # 观察以 role=tool 回灌到第二轮请求
        roles = [m.role for m in router.calls[1].messages]
        self.assertIn("tool", roles)
        self.assertIn("结果", [m.content for m in router.calls[1].messages])

    def test_max_rounds_stops(self):
        router = _Router([_tool_response()])
        planner = ModelPlanner(router, max_rounds=2)
        actions = planner("x", {"plan_calls": 2})
        self.assertEqual(actions[0]["type"], "final")
        self.assertIn("最大规划轮次", actions[0]["content"])

    def test_router_failure_degrades(self):
        router = _Router([RuntimeError("offline")])
        planner = ModelPlanner(router)
        actions = planner("x", {"plan_calls": 0})
        self.assertEqual(actions[0]["type"], "final")
        self.assertIn("模型规划失败", actions[0]["content"])

    def test_no_tools_exposed_without_schema(self):
        router = _Router([_final_response("ok")])
        planner = ModelPlanner(router)
        planner("x", {"plan_calls": 0})
        self.assertIsNone(router.calls[0].tools)

    def test_reflection_on_failure(self):
        """ReflectionStep：失败 observation 必须以 system 反思提示回送模型。"""
        router = _Router([_final_response("改用别的方法")])
        planner = ModelPlanner(router, max_reflections=2)
        state = {
            "plan_calls": 1,
            "observations": [{"tool": "search", "ok": False, "text": "连接超时"}],
        }
        planner("查一下", state)
        contents = [m.content for m in router.calls[0].messages]
        self.assertTrue(any("【反思】" in c for c in contents), "必须注入反思提示")
        self.assertTrue(any("连接超时" in c for c in contents), "必须带上错误原文")
        self.assertEqual(planner.reflections, 1)

    def test_reflection_capped(self):
        """反思次数有上限，不无限自省。"""
        router = _Router([_final_response("ok")])
        planner = ModelPlanner(router, max_reflections=1)
        state = {"plan_calls": 1, "observations": [{"tool": "t", "ok": False, "text": "err"}]}
        planner("x", state)   # 第 1 次：注入
        planner("x", state)   # 第 2 次：已达上限，不再注入
        self.assertEqual(planner.reflections, 1)
        second = [m.content for m in router.calls[1].messages]
        self.assertFalse(any("【反思】" in c for c in second))

    def test_no_reflection_on_success(self):
        router = _Router([_final_response("ok")])
        planner = ModelPlanner(router)
        planner("x", {"plan_calls": 1, "observations": [{"tool": "t", "ok": True, "text": "fine"}]})
        contents = [m.content for m in router.calls[0].messages]
        self.assertFalse(any("【反思】" in c for c in contents))


if __name__ == "__main__":
    unittest.main()
