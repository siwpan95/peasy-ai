"""ModelPlanner：模型驱动的 Agent 规划器（阶段 2，2026-12-06）。

承接《AI能力缺口评估与改造路线》P1-1：
- 把 model-emitted tool_calls 转成现有 Action（{"type":"tool","tool":...,"args":...}）；
- observation 以 role=tool 追加回模型，形成 模型→动作→观察→模型 的 while 循环；
- 复用状态图与检查点，只替换 plan 节点实现；
- 最大轮次（默认 8）与 router.breaker 防死循环；
- **工具白名单**：只暴露 AgentSpec.tools 授权的 schema，未授权工具不进提示词。

注意：本类不执行工具（Agent._act 负责），不持有状态；可注入 router 便于测试。
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..models.types import ChatRequest, Message, ToolCall


class ModelPlanner:
    name = "model"

    def __init__(
        self,
        router: Any,
        *,
        tool_schemas: Optional[List[Dict[str, Any]]] = None,
        max_rounds: int = 8,
        max_reflections: int = 2,
        system_prompt: str = "",
        model: Optional[str] = None,
    ) -> None:
        self.router = router
        self.tool_schemas = list(tool_schemas or [])
        self.max_rounds = max(1, int(max_rounds))
        self.max_reflections = max(0, int(max_reflections))
        self.system_prompt = str(system_prompt or "你是工具使用者：需要信息时调用工具，拿到结果后继续决策；完成时直接给最终回答。")
        self.model = model
        self.last_raw: List[Dict[str, Any]] = []
        self.reflections = 0

    def _reflection_hint(self, state: Dict[str, Any]) -> str:
        """ReflectionStep（报告 241 行）：把失败的 observation 与校验结果显式回送模型。

        触发条件：最近一条 observation 的 ok=False，且尚未超过 max_reflections。
        不自动重试同一工具——只给模型「上一动作为何失败」的显式信号，让它换参数/换工具。
        """
        observations = state.get("observations") or []
        if not observations:
            return ""
        last = observations[-1]
        if last.get("ok", True):
            return ""
        if self.reflections >= self.max_reflections:
            return ""
        self.reflections += 1
        return (
            "【反思】上一步工具调用失败，不要重复同样的调用。\n"
            f"工具：{last.get('tool')}\n"
            f"错误：{str(last.get('text') or '')[:300]}\n"
            "请分析失败原因（参数错误 / 工具不适用 / 前置条件缺失），"
            "改用不同参数或不同工具；若无法完成，直接给出最终回答并说明卡点。"
        )

    def __call__(self, task: str, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        rounds = int(state.get("plan_calls", 0))
        if rounds >= self.max_rounds:
            return [{"type": "final", "content": f"达到最大规划轮次 {self.max_rounds}，停止。"}]

        messages: List[Message] = [Message(role="system", content=self.system_prompt)]
        messages.append(Message(role="user", content=str(task)))
        for obs in state.get("observations") or []:
            messages.append(Message(
                role="tool",
                name=str(obs.get("tool") or ""),
                content=str(obs.get("text") or ""),
                tool_call_id=str(obs.get("tool_call_id") or ""),
            ))
        hint = self._reflection_hint(state)
        if hint:
            messages.append(Message(role="system", content=hint))

        req = ChatRequest(
            messages=messages,
            model=self.model,
            tools=self.tool_schemas or None,
            max_tokens=1024,
        )
        try:
            response = self.router.chat(req)
        except Exception as exc:
            return [{"type": "final", "content": f"模型规划失败，停止：{exc}"}]

        calls: List[ToolCall] = list(getattr(response, "tool_calls", None) or [])
        self.last_raw = [c.to_dict() if hasattr(c, "to_dict") else {"name": c.name, "arguments": c.arguments}
                         for c in calls]
        actions: List[Dict[str, Any]] = []
        for call in calls:
            name = str(getattr(call, "name", "") or "")
            if not name:
                continue
            args = getattr(call, "arguments", "{}")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (ValueError, TypeError):
                    args = {}
            actions.append({
                "type": "tool",
                "tool": name,
                "args": args if isinstance(args, dict) else {},
                "tool_call_id": str(getattr(call, "id", "") or ""),
            })
        if actions:
            return actions
        content = str(getattr(getattr(response, "message", None), "content", "") or "")
        return [{"type": "final", "content": content or "模型未给出动作或最终回答"}]


def build_model_planner(router: Any, spec: Any, *, max_rounds: int = 8,
                        system_prompt: str = "") -> ModelPlanner:
    """按 AgentSpec 的授权工具生成 schema（未授权工具不暴露），构造 planner。"""
    schemas: List[Dict[str, Any]] = []
    allowed = set(getattr(spec, "tools", None) or [])
    tools = getattr(spec, "tool_schemas", None) or []
    for schema in tools:
        name = str(schema.get("function", {}).get("name") or schema.get("name") or "")
        if not allowed or name in allowed:
            schemas.append(schema)
    return ModelPlanner(
        router,
        tool_schemas=schemas,
        max_rounds=max_rounds,
        system_prompt=system_prompt,
    )


__all__ = ["ModelPlanner", "build_model_planner"]
