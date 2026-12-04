"""编排层：图执行、检查点、副作用去重、中断恢复、工作流、Agent、多智能体、调度。"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.actions import ToolExecutor, build_registry
from easy_ai.kernel import Config
from easy_ai.kernel.errors import CheckpointError, ContractError, FeatureDisabled, ToolError
from easy_ai.orchestration import (
    END,
    Agent,
    AgentRegistry,
    AgentSpec,
    JsonCheckpointStore,
    MemoryCheckpointStore,
    Orchestrator,
    Scheduler,
    ScriptedPlanner,
    StateGraph,
    Supervisor,
    Workflow,
    render,
)


class _Counter:
    """模拟外部副作用：每次调用都+1，并记录到文件，便于跨 store 断言。"""

    def __init__(self, path: Path) -> None:
        self.path = path

    def bump(self) -> int:
        current = int(self.path.read_text(encoding="utf-8")) if self.path.exists() else 0
        current += 1
        self.path.write_text(str(current), encoding="utf-8")
        return current

    @property
    def value(self) -> int:
        return int(self.path.read_text(encoding="utf-8")) if self.path.exists() else 0


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = JsonCheckpointStore({"dir": str(self.root / "runs")})

    def tearDown(self):
        self.tmp.cleanup()

    def _linear(self):
        graph = StateGraph("linear")
        graph.add_node("a", lambda state: {"x": 1})
        graph.add_node("b", lambda state: {"y": state["x"] + 1})
        graph.add_edge("a", "b")
        graph.add_edge("b", END)
        graph.set_entry("a")
        return graph

    def test_run_records_history(self):
        result = self._linear().compile(store=self.store).run({}, thread_id="t1")
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.state, {"x": 1, "y": 2})
        self.assertEqual([item["node"] for item in result.history], ["a", "b"])

    def test_resume_after_failure(self):
        calls = {"b": 0}

        def flaky(state):
            calls["b"] += 1
            if calls["b"] == 1:
                raise RuntimeError("外部服务 500")
            return {"done": True}

        graph = StateGraph("flaky")
        graph.add_node("a", lambda state: {"x": 1})
        graph.add_node("b", flaky)
        graph.add_edge("a", "b")
        graph.add_edge("b", END)
        graph.set_entry("a")
        compiled = graph.compile(store=self.store)

        first = compiled.run({}, thread_id="t2")
        self.assertEqual(first.status, "failed")
        self.assertIn("500", first.error)
        self.assertEqual(first.next_node, "b")

        second = compiled.resume("t2")
        self.assertEqual(second.status, "finished")
        self.assertTrue(second.state["done"])
        self.assertEqual(calls["b"], 2)

    def test_resume_does_not_repeat_side_effect(self):
        counter = _Counter(self.root / "count.txt")
        graph = StateGraph("side")
        graph.add_node("charge", lambda state: {"charged": counter.bump()}, side_effect=True)
        graph.add_node("boom", lambda state: (_ for _ in ()).throw(RuntimeError("崩了")))
        graph.add_edge("charge", "boom")
        graph.add_edge("boom", END)
        graph.set_entry("charge")
        compiled = graph.compile(store=self.store)

        first = compiled.run({}, thread_id="t3")
        self.assertEqual(first.status, "failed")
        self.assertEqual(counter.value, 1)

        # 第二次仍失败，但 charge 不会被重复执行
        second = compiled.resume("t3")
        self.assertEqual(second.status, "failed")
        self.assertEqual(counter.value, 1)

        # 契约层面：首次执行前就写 intent，即便「副作用做了但检查点没落盘」也不会重放
        self.store.effect_intent("t4", "charge#1")
        graph2 = StateGraph("side2")
        graph2.add_node("charge", lambda state: {"charged": counter.bump()}, side_effect=True)
        graph2.add_edge("charge", END)
        graph2.set_entry("charge")
        third = graph2.compile(store=self.store).run({}, thread_id="t4")
        self.assertEqual(third.status, "finished")
        self.assertEqual(counter.value, 1)
        self.assertEqual(third.skipped_effects, ["charge#1"])

    def test_interrupt_then_resume(self):
        counter = _Counter(self.root / "count2.txt")
        graph = StateGraph("interrupt")
        graph.add_node("a", lambda state: {"a": 1})
        graph.add_node("b", lambda state: {"b": counter.bump()}, side_effect=True)
        graph.add_edge("a", "b")
        graph.add_edge("b", END)
        graph.set_entry("a")
        compiled = graph.compile(store=self.store)

        first = compiled.run({}, thread_id="t5", interrupt_before=("b",))
        self.assertEqual(first.status, "interrupted")
        self.assertEqual(first.next_node, "b")
        self.assertEqual(counter.value, 0)

        second = compiled.resume("t5")
        self.assertEqual(second.status, "finished")
        self.assertEqual(counter.value, 1)

    def test_max_steps_guard(self):
        graph = StateGraph("loop", max_steps=3)
        graph.add_node("spin", lambda state: {"n": state.get("n", 0) + 1})
        graph.add_conditional_edge("spin", lambda state: "spin")
        graph.set_entry("spin")
        result = graph.compile(store=self.store).run({}, thread_id="t6")
        self.assertEqual(result.status, "failed")
        self.assertIn("预算", result.error)

    def test_conditional_branch(self):
        graph = StateGraph("branch")
        graph.add_node("start", lambda state: {"go": state.get("seed", 0) > 0})
        graph.add_node("yes", lambda state: {"path": "yes"})
        graph.add_node("no", lambda state: {"path": "no"})
        graph.add_edge("start", "yes")
        graph.set_entry("start")
        # 用条件边覆盖 start 的固定边
        graph.add_conditional_edge("start", lambda state: "yes" if state["go"] else "no")
        graph.add_edge("yes", END)
        graph.add_edge("no", END)
        compiled = graph.compile(store=self.store)
        self.assertEqual(compiled.run({"seed": 1}, thread_id="t7").state["path"], "yes")
        self.assertEqual(compiled.run({"seed": 0}, thread_id="t8").state["path"], "no")

    def test_replay(self):
        compiled = self._linear().compile(store=self.store)
        compiled.run({}, thread_id="t9")
        history = compiled.replay("t9")
        self.assertEqual([item["node"] for item in history], ["a", "b"])
        with self.assertRaises(CheckpointError):
            compiled.replay("missing")


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_memory_roundtrip(self):
        store = MemoryCheckpointStore()
        graph = StateGraph()
        graph.add_node("a", lambda state: {"x": 1})
        graph.add_edge("a", END)
        graph.set_entry("a")
        graph.compile(store=store).run({}, thread_id="m1")
        self.assertEqual(store.threads(), ["m1"])
        self.assertEqual(store.load("m1").step, 1)
        self.assertTrue(store.delete("m1"))
        self.assertFalse(store.delete("m1"))

    def test_json_effects_persist(self):
        path = str(self.root / "runs")
        store = JsonCheckpointStore({"dir": path})
        store.effect_intent("x1", "charge#1")
        reopened = JsonCheckpointStore({"dir": path})
        self.assertEqual(reopened.effect_state("x1", "charge#1"), "intent")
        reopened.effect_done("x1", "charge#1")
        self.assertEqual(reopened.effect_state("x1", "charge#1"), "done")
        self.assertEqual(reopened.effect_state("x1", "other#1"), "none")

    def test_corrupted_checkpoint_is_reported(self):
        store = JsonCheckpointStore({"dir": str(self.root / "runs")})
        store.dir.mkdir(parents=True, exist_ok=True)
        (store.dir / "bad.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(CheckpointError):
            store.load("bad")

    def test_future_schema_rejected(self):
        store = JsonCheckpointStore({"dir": str(self.root / "runs")})
        store.dir.mkdir(parents=True, exist_ok=True)
        (store.dir / "future.json").write_text(
            json.dumps({"schema": 99, "thread_id": "future"}), encoding="utf-8"
        )
        with self.assertRaises(CheckpointError):
            store.load("future")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config.load(
            overrides={
                "tools": {"enabled": True, "approval": {"mode": "never"}},
                "runtime": {"data_dir": str(self.root / ".peasy")},
            }
        )
        self.tools = ToolExecutor.from_config(self.config, build_registry(self.config))

    def tearDown(self):
        self.tmp.cleanup()

    def test_render(self):
        self.assertEqual(render("a={a} b={b}", {"a": 1}), "a=1 b=")
        self.assertEqual(render("{a}", {"a": "{b}"}), "{b}")  # 不递归，避免注入

    def test_from_dict_with_tool_step(self):
        workflow = Workflow.from_dict(
            {
                "name": "calc",
                "steps": [
                    {"name": "seed", "set": {"n": "6"}},
                    {"name": "mul", "tool": "math_eval", "args": {"expression": "7*{n}"}, "as": "product"},
                    {"name": "out", "template": "n={n} -> {product}"},
                ],
            },
            tools=self.tools,
        )
        result = workflow.run({"n": "6"})
        self.assertEqual(result.status, "finished")
        self.assertIn("42", result.state["out"])

    def test_step_failure_then_resume(self):
        attempts = {"n": 0}

        def flaky(state):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("第一次失败")
            return {"ok": True}

        workflow = Workflow("resume", store=JsonCheckpointStore({"dir": str(self.root / "runs")}))
        workflow.add_step("a", lambda state: {"a": 1})
        workflow.add_step("b", flaky)
        first = workflow.run({}, thread_id="w1")
        self.assertEqual(first.status, "failed")
        second = workflow.resume("w1")
        self.assertEqual(second.status, "finished")
        self.assertTrue(second.state["ok"])

    def test_invalid_definition(self):
        with self.assertRaises(ContractError):
            Workflow.from_dict({"name": "x", "steps": []})
        with self.assertRaises(ContractError):
            Workflow.from_dict({"name": "x", "steps": [{"name": "a"}]})
        with self.assertRaises(ContractError):
            Workflow.from_dict({"name": "x", "steps": [{"name": "a", "tool": "math_eval"}]})


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.agents_dir = self.root / "agents"
        self.agents_dir.mkdir()
        self.config = Config.load(
            overrides={
                "features": {"graph": True, "multiagent": True},
                "tools": {"enabled": True, "approval": {"mode": "never"}},
                "agents": {"dir": str(self.agents_dir)},
                "orchestration": {"checkpoint": {"backend": "json", "dir": str(self.root / "runs")}},
                "runtime": {"data_dir": str(self.root / ".peasy")},
            }
        )
        self.tools = ToolExecutor.from_config(self.config, build_registry(self.config))

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name: str, payload: dict) -> None:
        (self.agents_dir / f"{name}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    def test_spec_validation(self):
        with self.assertRaises(ContractError):
            AgentSpec.from_dict({})
        with self.assertRaises(ContractError):
            AgentSpec.from_dict({"name": "x", "script": [{"type": "shell"}]})
        with self.assertRaises(ContractError):
            AgentSpec.from_dict({"name": "x", "script": [{"type": "tool"}]})

    def test_load_dir_and_registry(self):
        self._write("calc", {"name": "calc", "description": "算数", "script": []})
        registry = AgentRegistry()
        self.assertEqual(registry.load_dir(self.agents_dir), 1)
        self.assertEqual(registry.names(), ["calc"])
        with self.assertRaises(ContractError):
            registry.add(AgentSpec(name="calc"))

    def test_agent_with_script(self):
        self._write(
            "calc",
            {
                "name": "calc",
                "tools": ["math_eval"],
                "script": [
                    {"type": "set", "key": "expr", "value": "6*7"},
                    {"type": "tool", "tool": "math_eval", "args": {"expression": "{expr}"}},
                    {"type": "final", "content": "结果={observations}"},
                ],
            },
        )
        orchestrator = Orchestrator(self.config, tools=self.tools)
        result = orchestrator.run_agent("calc", "算 6*7", thread_id="a1")
        self.assertEqual(result.status, "finished", result.error)
        self.assertTrue(result.state["observations"][0]["ok"])
        self.assertIn("42", result.state["observations"][0]["text"])

    def test_agent_tool_not_authorized(self):
        self._write(
            "bad",
            {
                "name": "bad",
                "tools": ["time_now"],
                "script": [{"type": "tool", "tool": "math_eval", "args": {"expression": "1+1"}}],
            },
        )
        orchestrator = Orchestrator(self.config, tools=self.tools)
        result = orchestrator.run_agent("bad", "x", thread_id="a2")
        self.assertEqual(result.status, "failed")
        self.assertIn("未授权", result.error)

    def test_agent_resume(self):
        self._write(
            "calc",
            {"name": "calc", "tools": ["math_eval"], "script": [{"type": "tool", "tool": "math_eval", "args": {"expression": "1+1"}}]},
        )
        orchestrator = Orchestrator(self.config, tools=self.tools)
        first = orchestrator.run_agent("calc", "x", thread_id="a3")
        self.assertEqual(first.status, "finished")
        self.assertEqual(orchestrator.resume("a3").status, "finished")

    def test_graph_flag_required(self):
        off = Config.load(overrides={"runtime": {"data_dir": str(self.root / ".peasy-off")}})
        with self.assertRaises(FeatureDisabled):
            Orchestrator.from_config(off)


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config.load(
            overrides={
                "features": {"graph": True, "multiagent": True},
                "tools": {"enabled": True, "approval": {"mode": "never"}},
                "runtime": {"data_dir": str(self.root / ".peasy")},
            }
        )
        self.tools = ToolExecutor.from_config(self.config, build_registry(self.config))

    def tearDown(self):
        self.tmp.cleanup()

    def _agent(self, name: str, script: list) -> Agent:
        spec = AgentSpec.from_dict({"name": name, "tools": ["math_eval"], "script": script})
        return Agent(spec, tools=self.tools)

    def test_two_agents_chain(self):
        researcher = self._agent(
            "researcher",
            [
                {"type": "tool", "tool": "math_eval", "args": {"expression": "5*5"}},
                {"type": "final", "content": "25"},
            ],
        )
        writer = self._agent("writer", [{"type": "final", "content": "基于 {upstream} 写成文"}])
        supervisor = Supervisor(
            {"researcher": researcher, "writer": writer},
            routes=[(("查", "算"), "researcher")],
            default="writer",
        )
        self.assertEqual(supervisor.route("帮我算一下"), "researcher")
        self.assertEqual(supervisor.route("写篇文章"), "writer")

        result = supervisor.run("算 5*5 并成文", chain=["researcher", "writer"])
        self.assertEqual(result.status, "finished")
        self.assertEqual(len(result.results), 2)
        self.assertIn("25", result.final)

    def test_parallel(self):
        one = self._agent("one", [{"type": "final", "content": "A"}])
        two = self._agent("two", [{"type": "final", "content": "B"}])
        supervisor = Supervisor({"one": one, "two": two})
        result = supervisor.run("x", chain=["one", "two"], parallel=True)
        self.assertEqual(result.status, "finished")
        self.assertEqual(len(result.results), 2)

    def test_unknown_agent(self):
        supervisor = Supervisor({"one": self._agent("one", [])})
        with self.assertRaises(ContractError):
            supervisor.run("x", chain=["missing"])


class SchedulerTests(unittest.TestCase):
    def test_injected_clock(self):
        now = {"t": 1000.0}
        scheduler = Scheduler(clock=lambda: now["t"])
        hits = []
        scheduler.every(60, lambda: hits.append("a") or "ok", name="a")
        self.assertEqual(scheduler.tick(), [])
        now["t"] = 1061.0
        results = scheduler.tick()
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["ok"])
        self.assertEqual(hits, ["a"])
        self.assertEqual(results[0]["next_at"], 1061.0 + 60)

    def test_failure_isolated(self):
        now = {"t": 0.0}
        scheduler = Scheduler(clock=lambda: now["t"])

        def boom():
            raise RuntimeError("炸了")

        scheduler.every(10, boom, name="bad")
        scheduler.every(10, lambda: "fine", name="good")
        now["t"] = 11.0
        results = {item["job"]: item for item in scheduler.tick()}
        self.assertFalse(results["bad"]["ok"])
        self.assertTrue(results["good"]["ok"])
        jobs = {item["name"]: item for item in scheduler.jobs()}
        self.assertEqual(jobs["bad"]["failures"], 1)

    def test_cancel(self):
        scheduler = Scheduler(clock=lambda: 0.0)
        scheduler.every(5, lambda: None, name="x")
        self.assertTrue(scheduler.cancel("x"))
        self.assertFalse(scheduler.cancel("x"))


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        agents = self.root / "agents"
        agents.mkdir()
        (agents / "calc.json").write_text(
            json.dumps(
                {
                    "name": "calc",
                    "description": "算数",
                    "tools": ["math_eval"],
                    "script": [{"type": "tool", "tool": "math_eval", "args": {"expression": "3*3"}}],
                }
            ),
            encoding="utf-8",
        )
        self.workflow = self.root / "wf.json"
        self.workflow.write_text(
            json.dumps(
                {
                    "name": "demo",
                    "steps": [
                        {"name": "seed", "set": {"n": "4"}},
                        {"name": "calc", "tool": "math_eval", "args": {"expression": "{n}*2"}, "as": "double"},
                        {"name": "out", "template": "double={double}"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.config_path = self.root / "c.json"
        self.config_path.write_text(
            json.dumps(
                {
                    "features": {"graph": True, "multiagent": True, "tools": True},
                    "tools": {"enabled": True, "approval": {"mode": "never"}},
                    "agents": {"dir": str(agents)},
                    "orchestration": {"checkpoint": {"backend": "json", "dir": str(self.root / "runs")}},
                    "runtime": {"data_dir": str(self.root / ".peasy")},
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, argv):
        import argparse

        from easy_ai.interfaces.cli import add_subparsers, dispatch

        parser = argparse.ArgumentParser(prog="peasy-ai")
        add_subparsers(parser.add_subparsers(dest="command"))
        args = parser.parse_args(argv)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            dispatch(args)
        return buffer.getvalue()

    def test_agent_list_and_run(self):
        listing = self._run(["agent", "list", "--config", str(self.config_path)])
        self.assertIn("calc", listing)
        output = self._run(
            ["agent", "run", "calc", "--task", "3*3", "--thread", "cli-a1", "--config", str(self.config_path)]
        )
        self.assertIn("finished", output)

    def test_run_workflow_and_replay(self):
        output = self._run(
            ["run", "--workflow", str(self.workflow), "--thread", "cli-w1", "--config", str(self.config_path)]
        )
        self.assertIn("finished", output)
        replay = self._run(["runs", "replay", "cli-w1", "--config", str(self.config_path)])
        self.assertIn("calc", replay)
        listing = self._run(["runs", "list", "--config", str(self.config_path)])
        self.assertIn("cli-w1", listing)

    def test_resume_from_cli(self):
        # 先用 Python 跑到一半中断，再用 CLI 恢复
        config = Config.load(str(self.config_path))
        store = JsonCheckpointStore({"dir": str(self.root / "runs")})
        workflow = Workflow.load(str(self.workflow), tools=ToolExecutor.from_config(config, build_registry(config)), store=store)
        state = {"n": "4", "__workflow_path__": str(self.workflow)}
        first = workflow.compile().run(state, thread_id="cli-r1", interrupt_before=("calc",))
        self.assertEqual(first.status, "interrupted")
        output = self._run(["runs", "resume", "cli-r1", "--config", str(self.config_path)])
        self.assertIn("finished", output)


if __name__ == "__main__":
    unittest.main()
