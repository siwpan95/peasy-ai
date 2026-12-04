"""MCP：编解码、无状态/握手两条路径、内存与真实 stdio 子进程、工具代理。"""

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.actions import ToolExecutor, build_registry
from easy_ai.actions.mcp import (
    PROTOCOL_VERSION,
    InMemoryTransport,
    McpClient,
    McpServer,
    McpToolProxy,
    RpcError,
    StdioTransport,
)
from easy_ai.actions.mcp import codec
from easy_ai.kernel import Config


def _config(tmpdir: str, tools: bool = True, mcp: bool = True) -> Config:
    return Config.load(
        overrides={
            "tools": {"enabled": tools, "approval": {"mode": "never"}, "sandbox": {"root": tmpdir}},
            "mcp": {"enabled": mcp},
            "runtime": {"data_dir": os.path.join(tmpdir, ".peasy")},
        }
    )


def _pair(config: Config):
    registry = build_registry(config)
    executor = ToolExecutor.from_config(config, registry)
    server = McpServer(registry, executor=executor)
    client_side, server_side = InMemoryTransport.pair()
    thread = threading.Thread(target=server.serve, args=(server_side,), daemon=True)
    thread.start()
    return McpClient(client_side, timeout_s=10), registry


class CodecTests(unittest.TestCase):
    def test_roundtrip_request(self):
        message = codec.request(1, "tools/list", {"a": 1})
        self.assertEqual(message["jsonrpc"], "2.0")
        parsed = codec.parse_line(codec.dump(message))
        self.assertEqual(codec.classify(parsed), "request")
        self.assertEqual(parsed["method"], "tools/list")

    def test_classify_variants(self):
        self.assertEqual(codec.classify({"jsonrpc": "2.0", "method": "x"}), "notification")
        self.assertEqual(codec.classify({"jsonrpc": "2.0", "id": 1, "result": {}}), "response")
        self.assertEqual(codec.classify({"jsonrpc": "2.0", "id": 1, "error": {}}), "error")
        self.assertEqual(codec.classify({"id": 1}), "invalid")
        self.assertEqual(codec.classify([]), "invalid")

    def test_parse_line_rejects_garbage(self):
        with self.assertRaises(RpcError) as ctx:
            codec.parse_line("{not json")
        self.assertEqual(ctx.exception.code, codec.PARSE_ERROR)
        with self.assertRaises(RpcError):
            codec.parse_line("   ")

    def test_failure_shape(self):
        payload = codec.failure(7, codec.METHOD_NOT_FOUND, "nope", {"x": 1})
        self.assertEqual(payload["error"]["code"], codec.METHOD_NOT_FOUND)
        self.assertEqual(payload["error"]["data"], {"x": 1})
        self.assertEqual(payload["id"], 7)

    def test_content_to_text(self):
        result = {
            "content": [
                {"type": "text", "text": "a"},
                {"type": "image", "mimeType": "image/png", "data": ""},
                {"type": "resource", "resource": {"uri": "file:///x"}},
            ]
        }
        text = codec.content_to_text(result)
        self.assertIn("a", text)
        self.assertIn("image/png", text)
        self.assertIn("file:///x", text)

    def test_structured_fallback(self):
        self.assertEqual(codec.content_to_text({"structuredContent": {"k": 1}}), '{"k": 1}')


class ServerClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = _config(self.tmp.name)
        self.client, self.registry = _pair(self.config)

    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()

    def test_initialize_handshake(self):
        info = self.client.connect()
        self.assertEqual(info["protocolVersion"], PROTOCOL_VERSION)
        self.assertFalse(self.client.stateless)
        self.assertEqual(self.client.server_info.get("name"), "peasy-ai")

    def test_list_and_call(self):
        self.client.connect()
        names = {item["name"] for item in self.client.list_tools()}
        self.assertIn("math_eval", names)
        result = self.client.call_tool("math_eval", {"expression": "3*7"})
        self.assertFalse(result["isError"])
        self.assertIn("21", result["content"][0]["text"])
        self.assertEqual(result["structuredContent"]["value"], 21)

    def test_unknown_method(self):
        self.client.connect()
        with self.assertRaises(RpcError) as ctx:
            self.client._request("no/such/method", {})
        self.assertEqual(ctx.exception.code, codec.METHOD_NOT_FOUND)

    def test_policy_error_becomes_is_error(self):
        self.client.connect()
        result = self.client.call_tool("read_file", {"path": "../../etc/passwd"})
        self.assertTrue(result["isError"])
        self.assertIn("POLICY_DENIED", result["content"][0]["text"])

    def test_unknown_tool_is_error(self):
        self.client.connect()
        result = self.client.call_tool("nope", {})
        self.assertTrue(result["isError"])

    def test_proxy_maps_risk_and_calls(self):
        self.client.connect()
        tools = {item["name"]: item for item in self.client.list_tools()}
        proxy = McpToolProxy(self.client, tools["math_eval"], server="demo")
        self.assertEqual(proxy.spec.name, "demo__math_eval")
        self.assertEqual(proxy.spec.risk, "read")
        from easy_ai.actions import ToolContext

        result = proxy(ToolContext(), expression="1+2")
        self.assertTrue(result.ok, result.error)
        self.assertIn("3", str(result.data))


class StatelessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = _config(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_compat_off_uses_stateless(self):
        registry = build_registry(self.config)
        executor = ToolExecutor.from_config(self.config, registry)
        server = McpServer(registry, executor=executor)
        client_side, server_side = InMemoryTransport.pair()
        threading.Thread(target=server.serve, args=(server_side,), daemon=True).start()
        client = McpClient(client_side, compat=False, timeout_s=10)
        try:
            client.connect()
            self.assertTrue(client.stateless)
            self.assertEqual(
                {item["name"] for item in client.list_tools()} >= {"math_eval"}, True
            )
        finally:
            client.close()

    def test_version_negotiation(self):
        registry = build_registry(self.config)
        server = McpServer(registry)
        response = server.handle(codec.request(1, "initialize", {"protocolVersion": "2025-03-26"}))
        self.assertEqual(response["result"]["protocolVersion"], "2025-03-26")
        response = server.handle(codec.request(2, "initialize", {"protocolVersion": "1999-01-01"}))
        self.assertEqual(response["result"]["protocolVersion"], PROTOCOL_VERSION)

    def test_notification_returns_none(self):
        server = McpServer(build_registry(self.config))
        self.assertIsNone(server.handle(codec.notification("notifications/initialized")))


@unittest.skipUnless(os.environ.get("PEASY_SKIP_STDIO_MCP") != "1", "按环境变量跳过真实子进程测试")
class StdioIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config_path = self.root / "c.json"
        self.config_path.write_text(
            json.dumps(
                {
                    "tools": {"enabled": True, "approval": {"mode": "never"}, "sandbox": {"root": str(self.root)}},
                    "mcp": {"enabled": True},
                }
            ),
            encoding="utf-8",
        )
        (self.root / "note.txt").write_text("stdio-file", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_serve_over_stdio(self):
        src = str(Path(__file__).resolve().parents[1] / "src")
        env = {"PYTHONPATH": src, "PYTHONIOENCODING": "utf-8"}
        command = [
            sys.executable,
            "-m",
            "easy_ai",
            "mcp",
            "serve",
            "--config",
            str(self.config_path),
        ]
        transport = StdioTransport(command, env=env)
        client = McpClient(transport, timeout_s=60)
        try:
            client.connect()
            names = {item["name"] for item in client.list_tools()}
            self.assertIn("read_file", names)
            result = client.call_tool("read_file", {"path": "note.txt"})
            self.assertFalse(result["isError"], result)
            self.assertIn("stdio-file", result["content"][0]["text"])
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
