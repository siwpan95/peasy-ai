"""状态图执行器：节点、边、条件边、步数/时间预算、逐步检查点。

执行语义（与 ``checkpoint`` 模块配套）：
1. 每步成功后写检查点（``next_node`` 指向下一步），崩溃只丢「当前步」；
2. 有副作用节点先记 intent 再执行、成功记 done；resume 时见到 intent 即跳过，
   标记 ``skipped_effects``，因此不会重复副作用（至多一次）；
3. ``interrupt_before`` 在指定节点前停下，状态落盘，可 ``resume`` 继续；
4. 节点异常 → 状态置 ``failed`` 并保存，不吞异常信息。
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..kernel.errors import CheckpointError
from .checkpoint import Checkpoint, CheckpointStore, MemoryCheckpointStore

_log = logging.getLogger(__name__)

END = "__end__"
START = "__start__"

NodeFn = Callable[[Dict[str, Any]], Any]
RouterFn = Callable[[Dict[str, Any]], str]


@dataclass
class Node:
    id: str
    fn: NodeFn
    side_effect: bool = False
    retries: int = 0


@dataclass
class RunResult:
    thread_id: str
    status: str  # finished / interrupted / failed
    state: Dict[str, Any] = field(default_factory=dict)
    steps: int = 0
    next_node: Optional[str] = None
    error: str = ""
    history: List[Dict[str, Any]] = field(default_factory=list)
    skipped_effects: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "finished"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "status": self.status,
            "steps": self.steps,
            "next_node": self.next_node,
            "error": self.error,
            "skipped_effects": list(self.skipped_effects),
            "state": self.state,
            "history": self.history,
        }


class StateGraph:
    def __init__(self, name: str = "graph", *, max_steps: int = 32, timeout_s: float = 120.0) -> None:
        self.name = name
        self.max_steps = int(max_steps)
        self.timeout_s = float(timeout_s)
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[str, str] = {}
        self.routers: Dict[str, RouterFn] = {}
        self.entry: Optional[str] = None

    # ------------------------------------------------------------------
    def add_node(
        self,
        node_id: str,
        fn: NodeFn,
        *,
        side_effect: bool = False,
        retries: int = 0,
    ) -> "StateGraph":
        if node_id in (END, START):
            raise ValueError(f"节点名保留：{node_id}")
        if node_id in self.nodes:
            raise ValueError(f"节点重复：{node_id}")
        self.nodes[node_id] = Node(node_id, fn, side_effect=side_effect, retries=int(retries))
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph":
        if src == END:
            raise ValueError("END 不能作为起点")
        self.edges[src] = dst
        self.routers.pop(src, None)
        return self

    def add_conditional_edge(self, src: str, router: RouterFn) -> "StateGraph":
        if src == END:
            raise ValueError("END 不能作为起点")
        self.routers[src] = router
        self.edges.pop(src, None)
        return self

    def set_entry(self, node_id: str) -> "StateGraph":
        self.entry = node_id
        return self

    # ------------------------------------------------------------------
    def compile(
        self,
        *,
        store: Optional[CheckpointStore] = None,
        events: Any = None,
        max_steps: Optional[int] = None,
        timeout_s: Optional[float] = None,
    ) -> "CompiledGraph":
        entry = self.entry or next(iter(self.nodes), None)
        if entry is None:
            raise ValueError("图没有任何节点")
        if entry not in self.nodes:
            raise ValueError(f"入口节点不存在：{entry}")
        for src in list(self.edges) + list(self.routers):
            if src not in self.nodes:
                raise ValueError(f"边的起点不存在：{src}")
        for dst in self.edges.values():
            if dst != END and dst not in self.nodes:
                raise ValueError(f"边的终点不存在：{dst}")
        return CompiledGraph(
            graph=self,
            entry=entry,
            store=store or MemoryCheckpointStore(),
            events=events,
            max_steps=int(max_steps if max_steps is not None else self.max_steps),
            timeout_s=float(timeout_s if timeout_s is not None else self.timeout_s),
        )


class CompiledGraph:
    def __init__(
        self,
        *,
        graph: StateGraph,
        entry: str,
        store: CheckpointStore,
        events: Any,
        max_steps: int,
        timeout_s: float,
    ) -> None:
        self.graph = graph
        self.entry = entry
        self.store = store
        self.events = events
        self.max_steps = max_steps
        self.timeout_s = timeout_s

    # ------------------------------------------------------------------
    def _emit(self, topic: str, payload: Dict[str, Any]) -> None:
        if self.events is None:
            return
        try:
            self.events.emit(topic, payload)
        except Exception as exc:  # pragma: no cover - 订阅方不影响主流程
            _log.debug("事件投递失败 %s：%s", topic, exc)

    def _next_node(self, node_id: str, state: Dict[str, Any]) -> Optional[str]:
        router = self.graph.routers.get(node_id)
        if router is not None:
            target = router(dict(state))
            if target != END and target not in self.graph.nodes:
                raise CheckpointError(f"条件边返回了不存在的节点：{target}（来自 {node_id}）")
            return target
        return self.graph.edges.get(node_id)

    # ------------------------------------------------------------------
    def run(
        self,
        state: Optional[Dict[str, Any]] = None,
        *,
        thread_id: Optional[str] = None,
        interrupt_before: Sequence[str] = (),
    ) -> RunResult:
        thread = thread_id or uuid.uuid4().hex[:12]
        current: Optional[str] = self.entry
        working: Dict[str, Any] = dict(state or {})
        history: List[Dict[str, Any]] = []
        step = 0
        skipped: List[str] = []
        started = time.perf_counter()

        self.store.save(Checkpoint(thread, 0, current, working, [], "running"))
        self._emit("graph.started", {"thread_id": thread, "entry": current, "graph": self.graph.name})

        while current and current != END:
            if step >= self.max_steps:
                return self._finish(
                    thread, "failed", working, step, current, history, skipped,
                    f"步数超预算（{self.max_steps}）",
                )
            if time.perf_counter() - started > self.timeout_s:
                return self._finish(
                    thread, "failed", working, step, current, history, skipped,
                    f"超时（{self.timeout_s}s）",
                )
            if current in interrupt_before:
                result = self._finish(thread, "interrupted", working, step, current, history, skipped, "")
                self._emit("graph.interrupted", {"thread_id": thread, "next": current})
                return result

            node = self.graph.nodes.get(current)
            if node is None:
                return self._finish(
                    thread, "failed", working, step, current, history, skipped,
                    f"节点不存在：{current}",
                )

            step += 1
            effect_key = f"{node.id}#{step}"
            skip_effect = False
            if node.side_effect:
                if self.store.effect_state(thread, effect_key) != "none":
                    skip_effect = True
                    skipped.append(effect_key)

            output: Any = None
            if skip_effect:
                output = working.get("__resumed_outputs__", {}).get(effect_key)
                _log.warning("跳过已执行副作用：%s（%s）", effect_key, thread)
            else:
                attempt = 0
                while True:
                    try:
                        if node.side_effect:
                            self.store.effect_intent(thread, effect_key)
                        output = node.fn(dict(working))
                        if node.side_effect:
                            self.store.effect_done(thread, effect_key)
                        break
                    except Exception as exc:
                        attempt += 1
                        if attempt > node.retries:
                            self._emit(
                                "graph.failed",
                                {"thread_id": thread, "node": node.id, "error": str(exc)},
                            )
                            return self._finish(
                                thread, "failed", working, step - 1, current, history, skipped, str(exc)
                            )

            if isinstance(output, dict):
                working.update(output)
            history.append(
                {
                    "step": step,
                    "node": node.id,
                    "skipped": skip_effect,
                    "output": output if isinstance(output, (dict, list, str, int, float, bool)) else str(output),
                }
            )

            try:
                nxt = self._next_node(node.id, working)
            except CheckpointError as exc:
                return self._finish(thread, "failed", working, step, current, history, skipped, exc.message)

            if node.side_effect and isinstance(output, dict):
                working.setdefault("__resumed_outputs__", {})[effect_key] = output

            status = "finished" if nxt in (END, None) else "running"
            self.store.save(Checkpoint(thread, step, nxt, working, history, status))
            self._emit(
                "graph.step",
                {"thread_id": thread, "node": node.id, "step": step, "next": nxt},
            )
            current = nxt

        return RunResult(
            thread_id=thread,
            status="finished",
            state=working,
            steps=step,
            next_node=None,
            history=history,
            skipped_effects=skipped,
        )

    # ------------------------------------------------------------------
    def resume(
        self,
        thread_id: str,
        *,
        interrupt_before: Sequence[str] = (),
    ) -> RunResult:
        thread = thread_id
        checkpoint = self.store.load(thread)
        if checkpoint is None:
            raise CheckpointError(f"找不到检查点：{thread_id}")
        if checkpoint.status == "finished":
            return RunResult(
                thread_id=thread_id,
                status="finished",
                state=checkpoint.state,
                steps=checkpoint.step,
                history=checkpoint.history,
            )
        state = dict(checkpoint.state)
        history = list(checkpoint.history)
        current = checkpoint.next_node or self.entry
        step = checkpoint.step
        skipped: List[str] = []
        started = time.perf_counter()

        self._emit("graph.resumed", {"thread_id": thread_id, "from": current, "step": step})

        while current and current != END:
            if step >= self.max_steps:
                return self._finish(
                    thread, "failed", state, step, current, history, skipped,
                    f"步数超预算（{self.max_steps}）",
                )
            if time.perf_counter() - started > self.timeout_s:
                return self._finish(
                    thread, "failed", state, step, current, history, skipped,
                    f"超时（{self.timeout_s}s）",
                )
            if current in interrupt_before:
                return self._finish(thread, "interrupted", state, step, current, history, skipped, "")

            node = self.graph.nodes.get(current)
            if node is None:
                return self._finish(
                    thread, "failed", state, step, current, history, skipped, f"节点不存在：{current}"
                )

            step += 1
            effect_key = f"{node.id}#{step}"
            skip_effect = node.side_effect and self.store.effect_state(thread, effect_key) != "none"
            if skip_effect:
                skipped.append(effect_key)
                _log.warning("resume 跳过已执行副作用：%s（%s）", effect_key, thread)

            output: Any = None
            if not skip_effect:
                try:
                    if node.side_effect:
                        self.store.effect_intent(thread, effect_key)
                    output = node.fn(dict(state))
                    if node.side_effect:
                        self.store.effect_done(thread, effect_key)
                except Exception as exc:
                    return self._finish(thread, "failed", state, step - 1, current, history, skipped, str(exc))

            if isinstance(output, dict):
                state.update(output)
                if node.side_effect:
                    state.setdefault("__resumed_outputs__", {})[effect_key] = output
            history.append(
                {
                    "step": step,
                    "node": node.id,
                    "skipped": skip_effect,
                    "output": output if isinstance(output, (dict, list, str, int, float, bool)) else str(output),
                }
            )

            try:
                nxt = self._next_node(node.id, state)
            except CheckpointError as exc:
                return self._finish(thread, "failed", state, step, current, history, skipped, exc.message)
            status = "finished" if nxt in (END, None) else "running"
            self.store.save(Checkpoint(thread, step, nxt, state, history, status))
            self._emit("graph.step", {"thread_id": thread, "node": node.id, "step": step, "next": nxt})
            current = nxt

        return RunResult(
            thread_id=thread_id,
            status="finished",
            state=state,
            steps=step,
            history=history,
            skipped_effects=skipped,
        )

    # ------------------------------------------------------------------
    def replay(self, thread_id: str) -> List[Dict[str, Any]]:
        checkpoint = self.store.load(thread_id)
        if checkpoint is None:
            raise CheckpointError(f"找不到检查点：{thread_id}")
        return checkpoint.history

    def _finish(
        self,
        thread: str,
        status: str,
        state: Dict[str, Any],
        step: int,
        next_node: Optional[str],
        history: List[Dict[str, Any]],
        skipped: List[str],
        error: str,
    ) -> RunResult:
        self.store.save(Checkpoint(thread, step, next_node, state, history, status, error))
        if status == "failed":
            self._emit("graph.failed", {"thread_id": thread, "error": error, "node": next_node})
        return RunResult(
            thread_id=thread,
            status=status,
            state=state,
            steps=step,
            next_node=next_node,
            error=error,
            history=history,
            skipped_effects=skipped,
        )


def chain(*steps: Tuple[str, NodeFn]) -> StateGraph:
    """便捷构造：线性流水线。``chain(("a", fa), ("b", fb))``。"""
    graph = StateGraph()
    names = []
    for name, fn in steps:
        graph.add_node(name, fn)
        names.append(name)
    for left, right in zip(names, names[1:]):
        graph.add_edge(left, right)
    graph.add_edge(names[-1], END)
    graph.set_entry(names[0])
    return graph


__all__ = ["CompiledGraph", "END", "Node", "RunResult", "START", "StateGraph", "chain"]
