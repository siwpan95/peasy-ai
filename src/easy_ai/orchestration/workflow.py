"""工作流：把「一串有名字的步骤」编成线性图，可来自代码也可来自 JSON。

JSON 形式只允许三种安全动作（不执行任意代码）：
- ``{"name": "x", "tool": "math_eval", "args": {...}, "as": "calc"}``
- ``{"name": "x", "set": {"key": "value"}}``
- ``{"name": "x", "template": "...{key}..."}`` → 结果写入 ``as``（默认同名）
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from ..kernel.errors import ContractError
from .checkpoint import CheckpointStore, MemoryCheckpointStore
from .graph import END, RunResult, StateGraph

_PLACEHOLDER = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def render(template: str, state: Mapping[str, Any]) -> str:
    def repl(match: re.Match) -> str:
        key = match.group(1)
        return str(state.get(key, ""))

    return _PLACEHOLDER.sub(repl, str(template))


class Workflow:
    def __init__(
        self,
        name: str,
        *,
        store: Optional[CheckpointStore] = None,
        events: Any = None,
        max_steps: int = 32,
    ) -> None:
        self.name = name
        self.store = store or MemoryCheckpointStore()
        self.events = events
        self.max_steps = max_steps
        self._steps: List[tuple] = []

    # ------------------------------------------------------------------
    def add_step(
        self,
        name: str,
        fn: Callable[[Dict[str, Any]], Any],
        *,
        side_effect: bool = False,
        retries: int = 0,
    ) -> "Workflow":
        if any(existing == name for existing, *_ in self._steps):
            raise ContractError(f"步骤重复：{name}")
        self._steps.append((name, fn, side_effect, retries))
        return self

    def add_tool_step(
        self,
        name: str,
        tool: str,
        args: Optional[Mapping[str, Any]] = None,
        *,
        tools: Any,
        output_key: Optional[str] = None,
    ) -> "Workflow":
        payload = dict(args or {})

        def _call(state: Dict[str, Any]) -> Dict[str, Any]:
            resolved = {key: render(value, state) if isinstance(value, str) else value for key, value in payload.items()}
            result = tools.call(tool, resolved)
            key = output_key or name
            return {key: result.to_text() if hasattr(result, "to_text") else str(result)}

        return self.add_step(name, _call, side_effect=True)

    # ------------------------------------------------------------------
    def to_graph(self) -> StateGraph:
        if not self._steps:
            raise ContractError("工作流没有任何步骤")
        graph = StateGraph(f"workflow:{self.name}", max_steps=self.max_steps)
        for name, fn, side_effect, retries in self._steps:
            graph.add_node(name, fn, side_effect=side_effect, retries=retries)
        names = [item[0] for item in self._steps]
        for left, right in zip(names, names[1:]):
            graph.add_edge(left, right)
        graph.add_edge(names[-1], END)
        graph.set_entry(names[0])
        return graph

    def compile(self):
        return self.to_graph().compile(store=self.store, events=self.events)

    def run(self, state: Optional[Dict[str, Any]] = None, *, thread_id: Optional[str] = None) -> RunResult:
        return self.compile().run(state, thread_id=thread_id)

    def resume(self, thread_id: str) -> RunResult:
        return self.compile().resume(thread_id)

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "steps": [
                {"name": name, "side_effect": side_effect, "retries": retries}
                for name, _fn, side_effect, retries in self._steps
            ],
        }

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        tools: Any = None,
        store: Optional[CheckpointStore] = None,
    ) -> "Workflow":
        name = str(data.get("name") or "workflow")
        workflow = cls(name, store=store)
        steps = data.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ContractError("workflow.steps 必须是非空数组")
        for index, item in enumerate(steps):
            if not isinstance(item, Mapping):
                raise ContractError(f"steps[{index}] 必须是对象")
            step_name = str(item.get("name") or f"step{index + 1}")
            if "tool" in item:
                if tools is None:
                    raise ContractError(f"steps[{index}] 用到了 tool，但没有提供执行器")
                workflow.add_tool_step(
                    step_name,
                    str(item["tool"]),
                    item.get("args") or {},
                    tools=tools,
                    output_key=item.get("as"),
                )
            elif "set" in item:
                values = dict(item.get("set") or {})

                def _set(state: Dict[str, Any], values=values) -> Dict[str, Any]:
                    return {
                        key: render(value, state) if isinstance(value, str) else value
                        for key, value in values.items()
                    }

                workflow.add_step(step_name, _set)
            elif "template" in item:
                key = str(item.get("as") or step_name)
                template = str(item["template"])

                def _tpl(state: Dict[str, Any], template=template, key=key) -> Dict[str, Any]:
                    return {key: render(template, state)}

                workflow.add_step(step_name, _tpl)
            else:
                raise ContractError(f"steps[{index}] 需要 tool / set / template 之一")
        return workflow

    @classmethod
    def load(cls, path: str | Path, *, tools: Any = None, store: Optional[CheckpointStore] = None) -> "Workflow":
        target = Path(path).expanduser()
        if not target.exists():
            raise ContractError(f"工作流文件不存在：{target}")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ContractError(f"工作流文件无法解析：{target}（{exc}）") from exc
        return cls.from_dict(payload, tools=tools, store=store)


__all__ = ["Workflow", "render"]
