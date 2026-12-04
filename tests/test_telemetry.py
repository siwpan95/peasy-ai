"""可观测：span 结构、导出脱敏、OTel 字段体检、指标、配置装配。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel import Config
from easy_ai.telemetry import (
    GEN_AI_OPERATION,
    GEN_AI_SYSTEM,
    JsonlExporter,
    MemoryExporter,
    Metrics,
    NullExporter,
    Span,
    Tracer,
    check_span,
    check_traces,
    redact_attributes,
    summary,
    tracer_from_config,
)


class SpanTests(unittest.TestCase):
    def test_ids_and_parent(self):
        tracer = Tracer(MemoryExporter())
        with tracer.span("outer", "chat"):
            with tracer.span("inner", "execute_tool", **{"tool.name": "math_eval"}):
                pass
        spans = tracer.exporter.all()
        self.assertEqual(len(spans), 2)
        inner, outer = spans  # 内层先结束先导出
        self.assertEqual(inner.parent_id, outer.span_id)
        self.assertEqual(inner.trace_id, outer.trace_id)
        self.assertEqual(len(outer.trace_id), 32)
        self.assertEqual(len(inner.span_id), 16)

    def test_roundtrip(self):
        span = Span("x", "chat")
        span.set(model="m").add_event("retry", attempt=2)
        span.finish()
        restored = Span.from_dict(span.to_dict())
        self.assertEqual(restored.name, "x")
        self.assertEqual(restored.attributes["model"], "m")
        self.assertEqual(restored.duration_ms, span.duration_ms)

    def test_error_status_on_exception(self):
        exporter = MemoryExporter()
        tracer = Tracer(exporter)
        with self.assertRaises(RuntimeError):
            with tracer.span("boom", "step"):
                raise RuntimeError("x")
        self.assertEqual(exporter.all()[0].status, "error")
        self.assertEqual(tracer.open_spans(), 0)


class ExporterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "traces.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def _read(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_redaction_and_no_content(self):
        exporter = JsonlExporter({"path": str(self.path), "capture_content": False})
        span = Span("chat", "chat")
        span.set(**{GEN_AI_OPERATION: "chat", GEN_AI_SYSTEM: "mock", "api_key": "sk-abcdefghijklmnopqrstuvwx",
                    "prompt": "用户隐私内容" * 20})
        exporter.export(span)
        record = self._read()[0]
        self.assertEqual(record["attributes"]["api_key"], "***")
        self.assertNotIn("prompt", record["attributes"])
        self.assertEqual(record["attributes"]["prompt.length"], 120)

    def test_capture_content_keeps_text_but_masks_secret(self):
        exporter = JsonlExporter({"path": str(self.path), "capture_content": True})
        span = Span("chat", "chat")
        span.set(prompt="包含 sk-abcdefghijklmnopqrstuvwx 的提示")
        exporter.export(span)
        record = self._read()[0]
        self.assertIn("的提示", record["attributes"]["prompt"])
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwx", record["attributes"]["prompt"])

    def test_redact_attributes_helper(self):
        cleaned = redact_attributes({"authorization": "Bearer abcdefghijklmnopqrst", "tool.name": "math_eval"})
        self.assertEqual(cleaned["authorization"], "***")
        self.assertEqual(cleaned["tool.name"], "math_eval")


class DoctorTests(unittest.TestCase):
    def _good(self):
        tracer = Tracer(MemoryExporter())
        with tracer.span("chat", "chat", **{GEN_AI_OPERATION: "chat", GEN_AI_SYSTEM: "mock"}):
            with tracer.span("tool", "execute_tool", **{"tool.name": "math_eval"}):
                pass
        return tracer.exporter.all()

    def test_valid_spans(self):
        report = check_traces(self._good())
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(report["spans"], 2)

    def test_bad_spans_detected(self):
        good = self._good()
        payload = good[0].to_dict()
        payload["trace_id"] = "short"
        payload["end"] = payload["start"] - 1
        payload["status"] = "weird"
        problems = check_span(payload)
        self.assertTrue(any("trace_id" in item for item in problems))
        self.assertTrue(any("end 早于 start" in item for item in problems))
        self.assertTrue(any("status" in item for item in problems))

    def test_missing_required_attribute(self):
        span = Span("chat", "chat")
        span.finish()
        problems = check_span(span.to_dict())
        self.assertTrue(any(GEN_AI_OPERATION in item for item in problems))

    def test_dangling_parent(self):
        span = Span("x", "step", parent_id="deadbeefdeadbeef")
        span.finish()
        problems = check_span(span.to_dict(), known_ids=set())
        self.assertTrue(any("parent_id" in item for item in problems))

    def test_summary(self):
        stats = summary(self._good())
        self.assertEqual(stats["spans"], 2)
        self.assertEqual(stats["errors"], 0)
        self.assertEqual(stats["by_kind"]["chat"], 1)


class MetricsTests(unittest.TestCase):
    def test_counters_and_percentiles(self):
        metrics = Metrics()
        metrics.inc("calls")
        metrics.inc("calls", 2)
        for value in (10, 20, 30, 40):
            metrics.observe("latency", value)
        snapshot = metrics.snapshot()
        self.assertEqual(snapshot["counters"]["calls"], 3.0)
        self.assertEqual(snapshot["timings"]["latency"]["count"], 4)
        self.assertEqual(snapshot["timings"]["latency"]["p50"], 20)
        self.assertEqual(snapshot["timings"]["latency"]["p95"], 40)
        self.assertEqual(snapshot["timings"]["latency"]["max"], 40)

    def test_timer(self):
        metrics = Metrics()
        with metrics.timer("work"):
            pass
        self.assertEqual(metrics.snapshot()["timings"]["work"]["count"], 1)

    def test_empty_snapshot(self):
        snapshot = Metrics().snapshot()
        self.assertEqual(snapshot, {"counters": {}, "timings": {}})


class IntegrationTests(unittest.TestCase):
    def test_tool_call_emits_span(self):
        import tempfile

        from easy_ai.actions import ToolExecutor, build_registry

        with tempfile.TemporaryDirectory() as tmp:
            config = Config.load(
                overrides={
                    "tools": {"enabled": True, "approval": {"mode": "never"}, "sandbox": {"root": tmp}},
                    "runtime": {"data_dir": tmp},
                }
            )
            exporter = MemoryExporter()
            executor = ToolExecutor.from_config(config, build_registry(config), tracer=Tracer(exporter))
            executor.call("math_eval", {"expression": "6*7"})
            spans = exporter.all()
            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0].kind, "execute_tool")
            self.assertEqual(spans[0].attributes.get("tool.name"), "math_eval")
            self.assertEqual(spans[0].status, "ok")
            self.assertGreater(spans[0].duration_ms, 0)

    def test_runtime_registers_chain(self):
        from easy_ai.guardrails import GuardChain
        from easy_ai.kernel.runtime import Runtime

        runtime = Runtime()
        chain = runtime.context.resolve("guards", "chain")
        self.assertIsInstance(chain, GuardChain)
        self.assertIsInstance(runtime.context.tracer.exporter, NullExporter)


class ConfigTests(unittest.TestCase):
    def test_disabled_gives_null_exporter(self):
        config = Config.load(overrides={"features": {"telemetry": False}})
        tracer = tracer_from_config(config)
        self.assertIsInstance(tracer.exporter, NullExporter)

    def test_enabled_gives_jsonl(self):
        config = Config.load(
            overrides={
                "features": {"telemetry": True},
                "telemetry": {"exporter": "jsonl", "path": ".tmp-x/traces.jsonl"},
            }
        )
        tracer = tracer_from_config(config)
        self.assertIsInstance(tracer.exporter, JsonlExporter)


if __name__ == "__main__":
    unittest.main()
