"""12 个核心 Protocol 的契约测试：Null / 最小实现必须满足协议。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.actions import DenyTool
from easy_ai.evaluation import EvalCase
from easy_ai.guardrails import AllowAllGuard
from easy_ai.kernel.contracts import (
    CheckpointStore,
    Component,
    Guard,
    IndexBackend,
    MemoryStore,
    ModelProvider,
    Pack,
    Planner,
    Retriever,
    Tool,
    TraceExporter,
    Transport,
)
from easy_ai.knowledge import NullIndex, NullRetriever
from easy_ai.memory import NullMemory
from easy_ai.models import NullProvider
from easy_ai.orchestration import MemoryCheckpointStore
from easy_ai.packs import PackManifest
from easy_ai.reasoning import SingleStepPlanner
from easy_ai.telemetry import NullExporter


class _DummyComponent:
    name = "dummy"

    def setup(self, ctx):
        return None

    def dispose(self):
        return None


class _DummyPack:
    manifest = PackManifest(name="dummy")

    def register(self, ctx):
        return None


class _DummyTransport:
    name = "dummy"

    def connect(self):
        return None

    def send(self, payload):
        return {}

    def recv(self):
        return {}

    def close(self):
        return None


class TestProtocols(unittest.TestCase):
    def test_twelve_protocols(self):
        pairs = [
            (Component, _DummyComponent()),
            (ModelProvider, NullProvider()),
            (Tool, DenyTool()),
            (MemoryStore, NullMemory()),
            (Retriever, NullRetriever()),
            (IndexBackend, NullIndex()),
            (Guard, AllowAllGuard()),
            (Planner, SingleStepPlanner()),
            (CheckpointStore, MemoryCheckpointStore()),
            (TraceExporter, NullExporter()),
            (Pack, _DummyPack()),
            (Transport, _DummyTransport()),
        ]
        self.assertEqual(len(pairs), 12)
        for protocol, instance in pairs:
            self.assertTrue(
                isinstance(instance, protocol),
                f"{type(instance).__name__} 不满足 {protocol.__name__}",
            )

    def test_null_provider_is_honest(self):
        provider = NullProvider()
        self.assertFalse(provider.available())
        self.assertEqual(provider.capabilities().context_window, 0)

    def test_deny_tool_returns_error(self):
        result = DenyTool()(None)
        self.assertFalse(result.ok)
        self.assertIn("未启用", result.error)

    def test_checkpoint_roundtrip(self):
        store = MemoryCheckpointStore()
        store.put("t1", 1, {"x": 1})
        store.put("t1", 2, {"x": 2})
        self.assertEqual(store.list("t1"), [1, 2])
        self.assertEqual(store.get("t1")["x"], 2)
        snapshot = store.get("t1", 1)
        snapshot["x"] = 99
        self.assertEqual(store.get("t1", 1)["x"], 1)

    def test_pack_manifest(self):
        manifest = PackManifest.from_dict({"name": "narrative", "version": "2.0.0"})
        self.assertEqual(manifest.name, "narrative")
        self.assertEqual(manifest.api, "2.0")

    def test_eval_case_defaults(self):
        case = EvalCase(id="q1", input="你好")
        self.assertEqual(case.max_steps, 8)
        self.assertFalse(case.must_cite)


if __name__ == "__main__":
    unittest.main()
