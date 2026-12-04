"""A2A：卡片校验、JSON-RPC 服务端、真实 HTTP 发现与调用、出网守卫。"""

import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.actions.a2a import A2AClient, A2AServer, AgentCard, AgentSkill
from easy_ai.actions.a2a.card import CARD_PATHS
from easy_ai.kernel.errors import PolicyDenied, ProtocolError
from easy_ai.orchestration import AgentSpec


def _card(url: str = "http://127.0.0.1:8000") -> AgentCard:
    return AgentCard(
        name="peasy-demo",
        description="测试用 A2A 服务",
        url=url,
        skills=[AgentSkill(id="calc", name="calc", description="算数", tags=["math"])],
    )


class CardTests(unittest.TestCase):
    def test_roundtrip(self):
        card = _card()
        payload = json.loads(json.dumps(card.to_dict(), ensure_ascii=False))
        restored = AgentCard.from_dict(payload)
        self.assertEqual(restored.name, card.name)
        self.assertEqual(restored.skills[0].id, "calc")
        self.assertEqual(restored.protocol_version, "1.0")

    def test_validate_rejects(self):
        with self.assertRaises(ProtocolError):
            AgentCard(name="", url="http://x").validate()
        with self.assertRaises(ProtocolError):
            AgentCard(name="x", url="ftp://x").validate()
        with self.assertRaises(ProtocolError):
            AgentCard.from_json("{not json")

    def test_for_agents(self):
        specs = [AgentSpec(name="calc", description="算数", tools=["math_eval"])]
        card = AgentCard.for_agents(specs, url="http://127.0.0.1:1", name="peasy")
        self.assertEqual(card.skills[0].id, "calc")
        self.assertEqual(card.skills[0].tags, ["math_eval"])

    def test_card_paths_declared(self):
        self.assertIn("/.well-known/agent-card.json", CARD_PATHS)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.server = A2AServer(lambda text, ctx: f"echo:{text}", card=_card())

    def test_message_send(self):
        response = self.server.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "message/send",
                "params": {"message": {"role": "user", "parts": [{"kind": "text", "text": "你好"}]}},
            }
        )
        result = response["result"]
        self.assertEqual(result["kind"], "task")
        self.assertEqual(result["status"]["state"], "completed")
        self.assertIn("echo:你好", result["artifacts"][0]["parts"][0]["text"])

        fetched = self.server.handle(
            {"jsonrpc": "2.0", "id": 2, "method": "tasks/get", "params": {"id": result["id"]}}
        )
        self.assertEqual(fetched["result"]["id"], result["id"])

    def test_cancel_completed_rejected(self):
        response = self.server.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "message/send",
                "params": {"message": {"parts": [{"kind": "text", "text": "x"}]}},
            }
        )
        task_id = response["result"]["id"]
        cancel = self.server.handle(
            {"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel", "params": {"id": task_id}}
        )
        self.assertEqual(cancel["error"]["code"], -32002)

    def test_unknown_method_and_unknown_task(self):
        bad = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "no/such"})
        self.assertEqual(bad["error"]["code"], -32601)
        missing = self.server.handle({"jsonrpc": "2.0", "id": 2, "method": "tasks/get", "params": {"id": "nope"}})
        self.assertEqual(missing["error"]["code"], -32001)

    def test_runner_failure_becomes_failed_task(self):
        def boom(text, ctx):
            raise RuntimeError("内部炸了")

        server = A2AServer(boom, card=_card())
        response = server.handle(
            {"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": {"parts": [{"kind": "text", "text": "x"}]}}}
        )
        self.assertEqual(response["result"]["status"]["state"], "failed")
        self.assertIn("内部炸了", response["result"]["status"]["message"]["parts"][0]["text"])

    def test_http_surface(self):
        status, headers, body = self.server.handle_http("GET", "/.well-known/agent-card.json")
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers["Content-Type"])
        self.assertEqual(json.loads(body)["name"], "peasy-demo")

        status, _, body = self.server.handle_http(
            "POST",
            "/",
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": {"parts": [{"kind": "text", "text": "hi"}]}}}).encode("utf-8"),
        )
        self.assertEqual(status, 200)
        self.assertIn("echo:hi", body.decode("utf-8"))

        self.assertEqual(self.server.handle_http("GET", "/nope")[0], 404)
        self.assertEqual(self.server.handle_http("POST", "/", b"{bad json")[0], 400)


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.server = A2AServer(lambda text, ctx: f"reply:{text}", card=_card())
        self.httpd = self.server.serve("127.0.0.1", 0)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        # 卡片 url 与真实端口对齐
        self.server._card.url = self.base_url

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _client(self, **kwargs):
        return A2AClient(
            self.base_url,
            allow_hosts=["127.0.0.1"],
            allow_private=True,
            allow_ports=(self.port,),
            timeout_s=10,
            **kwargs,
        )

    def test_discover_and_send(self):
        client = self._client()
        card = client.discover()
        self.assertEqual(card.name, "peasy-demo")
        result = client.send_message("你好")
        self.assertEqual(result["status"]["state"], "completed")
        self.assertIn("reply:你好", result["artifacts"][0]["parts"][0]["text"])

    def test_discover_missing_card(self):
        client = self._client(card_path="/.well-known/missing.json")
        with self.assertRaises(ProtocolError) as ctx:
            client.discover()
        self.assertIn("未发现", ctx.exception.message)

    def test_private_blocked_without_flag(self):
        client = A2AClient(
            self.base_url,
            allow_hosts=["127.0.0.1"],
            allow_private=False,
            allow_ports=(self.port,),
        )
        with self.assertRaises(PolicyDenied):
            client.discover()

    def test_host_not_allowlisted(self):
        client = A2AClient(self.base_url, allow_hosts=["example.com"], allow_private=True, allow_ports=(self.port,))
        with self.assertRaises(PolicyDenied):
            client.discover()


if __name__ == "__main__":
    unittest.main()
