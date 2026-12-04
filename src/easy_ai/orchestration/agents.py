"""Agent：声明式定义（``agent.json``）+ 图执行 + 可注入规划器。

分工说清：
- ``AgentSpec`` 只描述「是什么」，可序列化、可版本化、可审阅；
- ``Agent`` 负责「怎么跑」：把 plan / act 两个节点编成图，复用检查点与副作用台账；
- 规划器可替换：默认 ``ScriptedPlanner``（按 spec.script 执行，便于离线与测试），
  也接受任意 ``Callable[[task, state], list[action]]``。模型驱动规划器依赖工具调用
  协议，放在 P6 与评测一起做，避免现在造一个没有回归门的「伪智能」。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from ..kernel.errors import ContractError, ToolError
from .checkpoint import CheckpointStore, MemoryCheckpointStore
from .graph import END, RunResult, StateGraph
from .workflow import render

_log = logging.getLogger(__name__)

_SPEC_KEYS = {
    "name",
    "description",
    "instructions",
    "model",
    "tools",
    "max_steps",
    "script",
    "metadata",
}


@dataclass
class AgentSpec:
    name: str
    description: str = ""
    instructions: str = ""
    model: str = ""
    tools: List[str] = field(default_factory=list)
    max_steps: int = 8
    script: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, source: str = "") -> "AgentSpec":
        if not isinstance(data, Mapping):
            raise ContractError("agent 定义必须是对象")
        unknown = sorted(set(data) - _SPEC_KEYS)
        if unknown:
            _log.warning("agent 定义包含未知字段（已忽略）：%s（%s）", unknown, source or "?")
        name = str(data.get("name") or "").strip()
        if not name:
            raise ContractError(f"agent 缺少 name：{source or '?'}")
        script = data.get("script") or []
        if not isinstance(script, list):
            raise ContractError(f"agent {name} 的 script 必须是数组")
        tools = data.get("tools") or []
        if not isinstance(tools, list):
            raise ContractError(f"agent {name} 的 tools 必须是数组")
        spec = cls(
            name=name,
            description=str(data.get("description") or ""),
            instructions=str(data.get("instructions") or ""),
            model=str(data.get("model") or ""),
            tools=[str(item) for item in tools],
            max_steps=int(data.get("max_steps") or 8),
            script=[dict(item) for item in script if isinstance(item, dict)],
            metadata=dict(data.get("metadata") or {}),
        )
        spec.validate()
        return spec

    @classmethod
    def load(cls, path: str | Path) -> "AgentSpec":
        target = Path(path).expanduser()
        if not target.exists():
            raise ContractError(f"agent 文件不存在：{target}")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ContractError(f"agent 文件无法解析：{target}（{exc}）") from exc
        return cls.from_dict(payload, source=str(target))

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not self.name:
            errors.append("name 不能为空")
        if self.max_steps < 1:
            errors.append("max_steps 必须 >=1")
        for index, item in enumerate(self.script):
            kind = str(item.get("type") or ("tool" if item.get("tool") else "final"))
            if kind not in ("tool", "final", "set"):
                errors.append(f"script[{index}] 未知动作类型：{kind}")
            if kind == "tool" and not item.get("tool"):
                errors.append(f"script[{index}] 缺少 tool")
        if errors:
            raise ContractError("；".join(errors))
        return errors

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "instructions": self.instructions,
            "model": self.model,
            "tools": list(self.tools),
            "max_steps": self.max_steps,
            "script": list(self.script),
            "metadata": dict(self.metadata),
        }


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: Dict[str, AgentSpec] = {}

    def add(self, spec: AgentSpec, *, replace: bool = False) -> None:
        if spec.name in self._agents and not replace:
            raise ContractError(f"agent 重复注册：{spec.name}")
        self._agents[spec.name] = spec

    def load_dir(self, path: str | Path) -> int:
        root = Path(path).expanduser()
        if not root.exists():
            return 0
        count = 0
        for item in sorted(root.glob("*.json")):
            self.add(AgentSpec.load(item), replace=True)
            count += 1
        return count

    def get(self, name: str) -> Optional[AgentSpec]:
        return self._agents.get(name)

    def names(self) -> List[str]:
        return sorted(self._agents)

    def all(self) -> List[AgentSpec]:
        return [self._agents[name] for name in self.names()]

    def __len__(self) -> int:
        return len(self._agents)


# ----------------------------------------------------------------------
# 规划器
# ----------------------------------------------------------------------
Planner = Callable[[str, Dict[str, Any]], List[Dict[str, Any]]]


class ScriptedPlanner:
    """按 spec.script 顺序出动作；脚本耗尽后输出最终回答。"""

    def __init__(self, spec: AgentSpec) -> None:
        self.spec = spec
        self._cursor = 0

    def __call__(self, task: str, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        if self._cursor < len(self.spec.script):
            action = dict(self.spec.script[self._cursor])
            self._cursor += 1
            action.setdefault("type", "tool" if action.get("tool") else "final")
            return [action]
        return [{"type": "final", "content": self._final_text(task, state)}]

    def _final_text(self, task: str, state: Dict[str, Any]) -> str:
        observations = state.get("observations") or []
        if observations:
            return str(observations[-1].get("text", ""))
        return f"[{self.spec.name}] {task}"


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------
class Agent:
    def __init__(
        self,
        spec: AgentSpec,
        *,
        tools: Any = None,
        planner: Optional[Planner] = None,
        store: Optional[CheckpointStore] = None,
        events: Any = None,
    ) -> None:
        self.spec = spec
        self.tools = tools
        self.store = store or MemoryCheckpointStore()
        self.events = events
        self.planner: Planner = planner or ScriptedPlanner(spec)

    # ------------------------------------------------------------------
    def _plan(self, state: Dict[str, Any]) -> Dict[str, Any]:
        task = str(state.get("task", ""))
        actions = self.planner(task, state) or []
        state["actions"] = actions + list(state.get("actions") or [])
        state["plan_calls"] = int(state.get("plan_calls", 0)) + 1
        return {"actions": state["actions"], "plan_calls": state["plan_calls"]}

    def _act(self, state: Dict[str, Any]) -> Dict[str, Any]:
        actions = list(state.get("actions") or [])
        if not actions:
            return {"final": f"[{self.spec.name}] 无动作可执行", "done": True}
        action = actions.pop(0)
        kind = str(action.get("type") or ("tool" if action.get("tool") else "final"))

        if kind == "final":
            return {
                "actions": actions,
                "final": render(str(action.get("content") or ""), state),
                "done": True,
            }

        if kind == "set":
            key = str(action.get("key") or "")
            if not key:
                raise ToolError("set 动作缺少 key")
            value = action.get("value")
            if isinstance(value, str):
                value = render(value, state)
            return {"actions": actions, key: value}

        name = str(action.get("tool") or "")
        if name and self.spec.tools and name not in self.spec.tools:
            raise ToolError(f"agent {self.spec.name} 未授权使用工具 {name}")
        if self.tools is None:
            raise ToolError(f"agent {self.spec.name} 未配置工具执行器，无法调用 {name}")

        args = {
            key: render(value, state) if isinstance(value, str) else value
            for key, value in (action.get("args") or {}).items()
        }
        result = self.tools.call(name, args)
        observation = {
            "tool": name,
            "ok": bool(getattr(result, "ok", False)),
            "text": result.to_text() if hasattr(result, "to_text") else str(result),
            "data": getattr(result, "data", None),
        }
        observations = list(state.get("observations") or [])
        observations.append(observation)
        return {"actions": actions, "observations": observations, "last": observation}

    # ------------------------------------------------------------------
    def build_graph(self) -> StateGraph:
        graph = StateGraph(f"agent:{self.spec.name}", max_steps=max(4, self.spec.max_steps * 2 + 2))
        graph.add_node("plan", self._plan)
        graph.add_node("act", self._act)
        graph.add_edge("plan", "act")
        graph.add_conditional_edge("act", lambda state: END if state.get("done") else "plan")
        graph.set_entry("plan")
        return graph

    def run(
        self,
        task: str,
        *,
        thread_id: Optional[str] = None,
        interrupt_before: tuple = (),
        **context: Any,
    ) -> RunResult:
        graph = self.build_graph().compile(store=self.store, events=self.events)
        payload = {"task": str(task), "agent": self.spec.name}
        payload.update(context)
        return graph.run(payload, thread_id=thread_id, interrupt_before=interrupt_before)

    def resume(self, thread_id: str, *, interrupt_before: tuple = ()) -> RunResult:
        return self.build_graph().compile(store=self.store, events=self.events).resume(
            thread_id, interrupt_before=interrupt_before
        )


__all__ = ["Agent", "AgentRegistry", "AgentSpec", "Planner", "ScriptedPlanner"]
