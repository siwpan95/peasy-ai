"""多智能体：Supervisor 按规则派活、串行/并行执行、汇总上游结果。

不做「自由对话式涌现」：可控的编排比聊天更像工程。路由规则显式（关键词 → Agent），
每个 worker 的输出以 ``upstream`` 形式传给下游，避免让下游去猜上下文。
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..kernel.errors import ContractError
from .agents import Agent
from .checkpoint import CheckpointStore, MemoryCheckpointStore
from .graph import RunResult

_log = logging.getLogger(__name__)


@dataclass
class WorkerResult:
    agent: str
    status: str
    output: str = ""
    thread_id: str = ""
    error: str = ""
    steps: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent": self.agent,
            "status": self.status,
            "output": self.output,
            "thread_id": self.thread_id,
            "error": self.error,
            "steps": self.steps,
        }


@dataclass
class MultiAgentResult:
    task: str
    status: str
    results: List[WorkerResult] = field(default_factory=list)
    final: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "finished"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "status": self.status,
            "final": self.final,
            "results": [item.to_dict() for item in self.results],
        }


class Supervisor:
    """规则路由 + 顺序协作。``routes`` 是 [(关键词元组, agent 名)]，按顺序匹配。"""

    def __init__(
        self,
        agents: Dict[str, Agent],
        *,
        routes: Optional[Sequence[tuple]] = None,
        default: Optional[str] = None,
        store: Optional[CheckpointStore] = None,
    ) -> None:
        if not agents:
            raise ContractError("Supervisor 至少需要一个 agent")
        self.agents = dict(agents)
        self.routes = [(tuple(keywords), name) for keywords, name in (routes or [])]
        self.default = default or next(iter(self.agents))
        if self.default not in self.agents:
            raise ContractError(f"默认 agent 不存在：{self.default}")
        self.store = store or MemoryCheckpointStore()

    # ------------------------------------------------------------------
    def route(self, task: str) -> str:
        text = str(task or "")
        for keywords, name in self.routes:
            if any(keyword and keyword in text for keyword in keywords):
                if name not in self.agents:
                    raise ContractError(f"路由指向不存在的 agent：{name}")
                return name
        return self.default

    def run(
        self,
        task: str,
        *,
        chain: Optional[Sequence[str]] = None,
        parallel: bool = False,
        thread_prefix: str = "multi",
    ) -> MultiAgentResult:
        plan = list(chain) if chain else [self.route(task)]
        for name in plan:
            if name not in self.agents:
                raise ContractError(f"不存在的 agent：{name}")

        if parallel:
            return self._run_parallel(task, plan, thread_prefix)

        results: List[WorkerResult] = []
        upstream: Dict[str, str] = {}
        for index, name in enumerate(plan):
            agent = self.agents[name]
            thread_id = f"{thread_prefix}-{index}-{name}"
            run = agent.run(task, thread_id=thread_id, upstream=dict(upstream))
            results.append(self._to_worker(name, run, thread_id))
            if run.status != "finished":
                return MultiAgentResult(task, run.status, results, final="")
            upstream[name] = str(run.state.get("final", ""))
        return MultiAgentResult(task, "finished", results, final=results[-1].output if results else "")

    # ------------------------------------------------------------------
    def _run_parallel(self, task: str, plan: Sequence[str], prefix: str) -> MultiAgentResult:
        def worker(index: int, name: str) -> WorkerResult:
            thread_id = f"{prefix}-{index}-{name}"
            run = self.agents[name].run(task, thread_id=thread_id)
            return self._to_worker(name, run, thread_id)

        with ThreadPoolExecutor(max_workers=min(4, len(plan))) as pool:
            futures = [pool.submit(worker, index, name) for index, name in enumerate(plan)]
            results = [future.result() for future in futures]
        status = "finished" if all(item.status == "finished" for item in results) else "failed"
        final = "\n".join(item.output for item in results if item.output)
        return MultiAgentResult(task, status, results, final=final)

    @staticmethod
    def _to_worker(name: str, run: RunResult, thread_id: str) -> WorkerResult:
        return WorkerResult(
            agent=name,
            status=run.status,
            output=str(run.state.get("final", "")),
            thread_id=thread_id,
            error=run.error,
            steps=run.steps,
        )

    def describe(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": name,
                "description": agent.spec.description,
                "tools": list(agent.spec.tools),
                "default": name == self.default,
            }
            for name, agent in self.agents.items()
        ]


__all__ = ["MultiAgentResult", "Supervisor", "WorkerResult"]
