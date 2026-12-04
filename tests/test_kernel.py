"""内核：注册表 / 事件 / 生命周期 / 容器 / Runtime。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel import (
    Config,
    Context,
    ContractError,
    EventBus,
    LifecycleManager,
    Registry,
    Runtime,
)


class _Component:
    def __init__(self, name, requires=(), fail=False):
        self.name = name
        self.requires = requires
        self.fail = fail
        self.calls = []

    def setup(self, ctx):
        self.calls.append("setup")
        if self.fail:
            raise RuntimeError(f"boom:{self.name}")

    def dispose(self):
        self.calls.append("dispose")


class TestRegistry(unittest.TestCase):
    def test_register_and_create(self):
        reg = Registry("demo")
        reg.register("a", lambda cfg: {"cfg": cfg, "name": "a"})
        self.assertTrue(reg.has("a"))
        self.assertEqual(reg.create("a", {"x": 1})["cfg"], {"x": 1})
        self.assertEqual(reg.names(), ["a"])

    def test_duplicate_requires_replace(self):
        reg = Registry("demo")
        reg.register("a", lambda: 1)
        with self.assertRaises(ContractError):
            reg.register("a", lambda: 2)
        reg.register("a", lambda: 2, replace=True)
        self.assertEqual(reg.create("a"), 2)

    def test_priority_order(self):
        reg = Registry("demo")
        reg.register("low", lambda: 1, priority=90)
        reg.register("high", lambda: 2, priority=10)
        self.assertEqual(reg.names(), ["high", "low"])

    def test_missing_raises(self):
        with self.assertRaises(ContractError):
            Registry("demo").create("nope")


class TestEventBus(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus()
        self.seen = []

    def tearDown(self):
        self.bus.close()

    def test_wildcard_and_priority(self):
        self.bus.on("model.*", lambda e: self.seen.append(("wild", e.topic)), priority=10)
        self.bus.on("model.response", lambda e: self.seen.append(("exact", e.topic)), priority=1)
        count = self.bus.emit("model.response", {"ok": True})
        self.assertEqual(count, 2)
        self.assertEqual([item[0] for item in self.seen], ["exact", "wild"])

    def test_handler_error_does_not_break(self):
        self.bus.on("x", lambda e: 1 / 0)
        self.bus.on("x", lambda e: self.seen.append("after"))
        self.bus.emit("x")
        self.assertEqual(self.seen, ["after"])


class TestLifecycle(unittest.TestCase):
    def test_topological_order_and_rollback(self):
        manager = LifecycleManager()
        a = _Component("a", requires=("b",))
        b = _Component("b")
        manager.add(a)
        manager.add(b)
        self.assertEqual(manager.order(), ["b", "a"])
        manager.start(Context(Config.load()))
        self.assertEqual(manager.state("a").value, "started")

        manager2 = LifecycleManager()
        ok = _Component("ok")
        bad = _Component("bad", requires=("ok",), fail=True)
        manager2.add(ok)
        manager2.add(bad)
        with self.assertRaises(RuntimeError):
            manager2.start(Context(Config.load()))
        self.assertIn("dispose", ok.calls)
        self.assertEqual(manager2.state("bad").value, "failed")

    def test_cycle_detected(self):
        manager = LifecycleManager()
        manager.add(_Component("a", requires=("b",)))
        manager.add(_Component("b", requires=("a",)))
        with self.assertRaises(ContractError):
            manager.order()


class TestContext(unittest.TestCase):
    def test_register_resolve_require(self):
        ctx = Context(Config.load())
        ctx.register("models", "local-tiny", lambda cfg=None: {"cfg": cfg or {}})
        self.assertIsNotNone(ctx.resolve("models"))
        self.assertIsNone(ctx.resolve("models", "missing"))
        with self.assertRaises(ContractError):
            ctx.require("models", "missing")

    def test_model_default_prefers_config(self):
        config = Config.load(overrides={"models": {"default": "b"}})
        ctx = Context(config)
        ctx.register("models", "a", lambda cfg=None: "a")
        ctx.register("models", "b", lambda cfg=None: "b")
        self.assertEqual(ctx.resolve("models"), "b")


class TestRuntime(unittest.TestCase):
    def test_start_stop(self):
        runtime = Runtime()
        self.assertFalse(runtime.started)
        runtime.start()
        self.assertTrue(runtime.started)
        info = runtime.info()
        from easy_ai._version import VERSION as _V
        self.assertEqual(info["version"], _V)
        self.assertIn("models", info["context"]["registries"])
        runtime.stop()
        self.assertFalse(runtime.started)

    def test_context_manager(self):
        with Runtime().start() as runtime:
            self.assertTrue(runtime.started)
        self.assertFalse(runtime.started)


if __name__ == "__main__":
    unittest.main()
