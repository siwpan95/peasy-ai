"""编排层门面：配置 → 检查点存储 / 工作流 / Agent / Supervisor，统一入口。

对外只有一件事要记牢：**断了就 ``resume(thread_id)``**。检查点里同时存了
「是谁在跑」（``__workflow_path__`` / ``__agent__``），所以恢复不需要重新描述意图。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..kernel.errors import CheckpointError, FeatureDisabled
from .agents import Agent, AgentRegistry, AgentSpec, Planner
from .checkpoint import CheckpointStore, create_store
from .graph import END, RunResult, StateGraph, chain
from .multi import MultiAgentResult, Supervisor
from .workflow import Workflow

_log = logging.getLogger(__name__)


@dataclass
class RunSummary:
    thread_id: str
    step: int
    status: str
    next_node: Optional[str]
    updated_at: float
    kind: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "step": self.step,
            "status": self.status,
            "next_node": self.next_node,
            "updated_at": self.updated_at,
            "kind": self.kind,
        }


class Orchestrator:
    def __init__(
        self,
        config: Any,
        *,
        tools: Any = None,
        events: Any = None,
    ) -> None:
        self.config = config
        self.tools = tools
        self.events = events
        backend = str(config.get("orchestration.checkpoint.backend", "json") or "json")
        directory = str(config.get("orchestration.checkpoint.dir", ".peasy/runs") or ".peasy/runs")
        self.store: CheckpointStore = create_store(backend, {"dir": directory})
        self.max_steps = int(config.get("orchestration.max_steps", 32) or 32)
        self.timeout_s = float(config.get("orchestration.timeout_s", 120) or 120)
        self.agents_dir = str(config.get("agents.dir", "agents") or "agents")
        self._agents: Optional[AgentRegistry] = None

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: Any, *, tools: Any = None, events: Any = None) -> "Orchestrator":
        if not bool(config.get("features.graph", False)):
            raise FeatureDisabled(
                "编排能力未启用；把 features.graph 设为 true 后重试",
                details={"feature": "graph"},
            )
        return cls(config, tools=tools, events=events)

    def require_multiagent(self) -> None:
        if not bool(self.config.get("features.multiagent", False)):
            raise FeatureDisabled(
                "多智能体未启用；把 features.multiagent 设为 true 后重试",
                details={"feature": "multiagent"},
            )

    # ------------------------------------------------------------------
    def agents(self) -> AgentRegistry:
        if self._agents is None:
            registry = AgentRegistry()
            registry.load_dir(self.agents_dir)
            self._agents = registry
        return self._agents

    def agent(self, name: str, *, planner: Optional[Planner] = None) -> Agent:
        spec = self.agents().get(name)
        if spec is None:
            raise CheckpointError(
                f"找不到 agent：{name}（目录 {self.agents_dir}）",
                details={"known": self.agents().names()},
            )
        return Agent(spec, tools=self.tools, planner=planner, store=self.store, events=self.events)

    def supervisor(self, names: Optional[List[str]] = None, **kwargs: Any) -> Supervisor:
        self.require_multiagent()
        registry = self.agents()
        chosen = names or registry.names()
        agents = {
            name: Agent(
                registry.get(name) or AgentSpec(name=name),
                tools=self.tools,
                store=self.store,
                events=self.events,
            )
            for name in chosen
        }
        return Supervisor(agents, store=self.store, **kwargs)

    # ------------------------------------------------------------------
    def workflow(self, name: str) -> Workflow:
        return Workflow(name, store=self.store, events=self.events, max_steps=self.max_steps)

    def run_workflow(
        self,
        workflow: Workflow,
        state: Optional[Dict[str, Any]] = None,
        *,
        thread_id: Optional[str] = None,
    ) -> RunResult:
        payload = dict(state or {})
        source = getattr(workflow, "path", None)
        if source:
            payload["__workflow_path__"] = str(source)
        return workflow.run(payload, thread_id=thread_id)

    def run_workflow_file(
        self,
        path: str,
        state: Optional[Dict[str, Any]] = None,
        *,
        thread_id: Optional[str] = None,
    ) -> RunResult:
        workflow = Workflow.load(path, tools=self.tools, store=self.store)
        workflow.path = str(Path(path).expanduser())  # type: ignore[attr-defined]
        return self.run_workflow(workflow, state, thread_id=thread_id)

    def run_agent(
        self,
        name: str,
        task: str,
        *,
        thread_id: Optional[str] = None,
        planner: Optional[Planner] = None,
    ) -> RunResult:
        return self.agent(name, planner=planner).run(task, thread_id=thread_id)

    def run_multi(
        self,
        task: str,
        *,
        chain: Optional[List[str]] = None,
        parallel: bool = False,
    ) -> MultiAgentResult:
        return self.supervisor().run(task, chain=chain, parallel=parallel)

    # ------------------------------------------------------------------
    def runs(self) -> List[RunSummary]:
        rows: List[RunSummary] = []
        for thread_id in self.store.threads():
            checkpoint = self.store.load(thread_id)
            if checkpoint is None:
                continue
            state = checkpoint.state or {}
            if state.get("__workflow_path__"):
                kind = "workflow"
            elif state.get("agent"):
                kind = f"agent:{state['agent']}"
            else:
                kind = "graph"
            rows.append(
                RunSummary(
                    thread_id=thread_id,
                    step=checkpoint.step,
                    status=checkpoint.status,
                    next_node=checkpoint.next_node,
                    updated_at=checkpoint.updated_at,
                    kind=kind,
                )
            )
        return sorted(rows, key=lambda item: item.updated_at, reverse=True)

    def show(self, thread_id: str) -> Dict[str, Any]:
        checkpoint = self.store.load(thread_id)
        if checkpoint is None:
            raise CheckpointError(f"找不到运行记录：{thread_id}")
        return checkpoint.to_dict()

    def replay(self, thread_id: str) -> List[Dict[str, Any]]:
        checkpoint = self.store.load(thread_id)
        if checkpoint is None:
            raise CheckpointError(f"找不到运行记录：{thread_id}")
        return checkpoint.history

    def resume(self, thread_id: str, *, interrupt_before: tuple = ()) -> RunResult:
        checkpoint = self.store.load(thread_id)
        if checkpoint is None:
            raise CheckpointError(f"找不到运行记录：{thread_id}")
        state = checkpoint.state or {}

        if state.get("agent"):
            name = str(state["agent"])
            spec = self.agents().get(name)
            if spec is None:
                raise CheckpointError(f"运行记录引用的 agent 已不存在：{name}")
            agent = Agent(spec, tools=self.tools, store=self.store, events=self.events)
            return agent.resume(thread_id, interrupt_before=interrupt_before)

        path = state.get("__workflow_path__")
        if path:
            workflow = Workflow.load(str(path), tools=self.tools, store=self.store)
            return workflow.resume(thread_id)

        raise CheckpointError(
            "该运行记录由调用方直接构造的图产生，无法仅凭 thread_id 恢复；"
            "请用相同图定义调用 graph.resume(thread_id)",
            details={"thread_id": thread_id},
        )

    def drop(self, thread_id: str) -> bool:
        return self.store.delete(thread_id)


__all__ = ["Orchestrator", "RunSummary"]
