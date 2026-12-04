"""模型层：provider / 路由 / 结构化输出 / 工具调用 / CLI。"""

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel import BudgetExceeded, Config, ProviderError
from easy_ai.models import (
    ChatRequest,
    Message,
    ModelCaps,
    ModelRouter,
    ToolCallAccumulator,
    generate_json,
    parse_tool_calls,
    to_openai_tools,
)
from easy_ai.models.providers.mock import MockProvider
from easy_ai.models.providers.ollama import OllamaProvider
from easy_ai.models.providers.openai_compat import OpenAICompatProvider


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def _send(self, status, payload, content_type="application/json"):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        model = payload.get("model", "")

        if self.path == "/v1/chat/completions":
            if model == "fail":
                self._send(500, {"error": "boom"})
                return
            if model == "bad":
                self._send(400, {"error": "bad request"})
                return
            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in ("你", "好", "世界"):
                    chunk = {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                done = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                return
            self._send(200, {
                "model": "test-model",
                "choices": [{
                    "message": {"role": "assistant", "content": "你好世界"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            })
            return

        if self.path == "/v1/embeddings":
            self._send(200, {
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 1, "embedding": [0.3, 0.4]},
                ]
            })
            return

        if self.path == "/api/chat":
            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for piece, done in (("你", False), ("好", True)):
                    line = {"message": {"content": piece}, "done": done}
                    self.wfile.write((json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8"))
                    self.wfile.flush()
                return
            self._send(200, {
                "model": "ollama-test",
                "message": {"role": "assistant", "content": "本地回答"},
                "done": True,
                "prompt_eval_count": 5,
                "eval_count": 6,
            })
            return

        if self.path == "/api/embed":
            self._send(200, {"embeddings": [[0.5, 0.6], [0.7, 0.8]]})
            return

        if self.path == "/api/embeddings":
            self._send(200, {"embedding": [0.9, 1.0]})
            return

        self._send(404, {"error": "not found"})


class _ServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)


class TestOpenAICompat(_ServerCase):
    def test_chat(self):
        provider = OpenAICompatProvider({"base_url": self.base_url, "model": "test", "api_key": "x"})
        response = provider.chat(ChatRequest(messages=[Message(role="user", content="hi")]))
        self.assertEqual(response.message.content, "你好世界")
        self.assertEqual(response.usage.total_tokens, 7)
        self.assertEqual(response.model, "test-model")

    def test_stream(self):
        provider = OpenAICompatProvider({"base_url": self.base_url, "model": "test", "api_key": "x"})
        text = "".join(delta.content for delta in provider.stream(
            ChatRequest(messages=[Message(role="user", content="hi")])
        ))
        self.assertEqual(text, "你好世界")

    def test_embed(self):
        provider = OpenAICompatProvider({"base_url": self.base_url, "model": "test", "api_key": "x"})
        vectors = provider.embed(["a", "b"])
        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])

    def test_retryable_and_non_retryable(self):
        provider = OpenAICompatProvider({"base_url": self.base_url, "model": "fail", "api_key": "x"})
        with self.assertRaises(ProviderError) as raised:
            provider.chat(ChatRequest(messages=[Message(role="user", content="hi")]))
        self.assertTrue(raised.exception.retryable)

        provider = OpenAICompatProvider({"base_url": self.base_url, "model": "bad", "api_key": "x"})
        with self.assertRaises(ProviderError) as raised:
            provider.chat(ChatRequest(messages=[Message(role="user", content="hi")]))
        self.assertFalse(raised.exception.retryable)

    def test_missing_base_url_is_unavailable(self):
        self.assertFalse(OpenAICompatProvider({"model": "x"}).available())


class TestOllama(_ServerCase):
    def test_chat_and_stream(self):
        provider = OllamaProvider({"base_url": self.base_url, "model": "ollama-test"})
        response = provider.chat(ChatRequest(messages=[Message(role="user", content="hi")]))
        self.assertEqual(response.message.content, "本地回答")
        self.assertEqual(response.usage.total_tokens, 11)
        text = "".join(delta.content for delta in provider.stream(
            ChatRequest(messages=[Message(role="user", content="hi")])
        ))
        self.assertEqual(text, "你好")

    def test_embed(self):
        provider = OllamaProvider({"base_url": self.base_url, "model": "ollama-test"})
        self.assertEqual(provider.embed(["a", "b"]), [[0.5, 0.6], [0.7, 0.8]])


class TestMockProvider(unittest.TestCase):
    def test_chat_stream_embed_rerank(self):
        provider = MockProvider({"prefix": "回声："})
        response = provider.chat(ChatRequest(messages=[Message(role="user", content="你好")]))
        self.assertEqual(response.message.content, "回声：你好")
        text = "".join(delta.content for delta in provider.stream(
            ChatRequest(messages=[Message(role="user", content="你好")])
        ))
        self.assertEqual(text, "回声：你好")
        vectors = provider.embed(["a", "b"])
        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), 16)
        scores = provider.rerank("苹果", ["苹果很好吃", "今天下雨"])
        self.assertGreater(scores[0], scores[1])


class TestRouter(_ServerCase):
    def _config(self, **overrides):
        base = {
            "models": {
                "default": "remote",
                "providers": {
                    "local-tiny": {"enabled": False},
                    "remote": {
                        "type": "openai_compat",
                        "enabled": True,
                        "base_url": self.base_url,
                        "api_key": "x",
                        "model": "fail",
                        "cost_per_1k_output": 10,
                        "quality": 90,
                    },
                    "mock": {"type": "mock", "enabled": True, "cost_per_1k_output": 0, "quality": 10},
                },
                "router": {"fallback": ["mock"], "strategy": "manual"},
            }
        }
        for key, value in overrides.items():
            base[key] = value
        return Config.load(overrides=base)

    def test_fallback_to_mock(self):
        router = ModelRouter(self._config())
        response = router.chat(ChatRequest(messages=[Message(role="user", content="hi")]))
        self.assertTrue(response.message.content.startswith("hi"))
        self.assertEqual([attempt["provider"] for attempt in router.last_attempts], ["remote", "mock"])

    def test_strategy_cost_first(self):
        router = ModelRouter(self._config())
        target = router.pick(strategy="cost_first")
        self.assertEqual(target.name, "mock")

    def test_budget(self):
        router = ModelRouter(self._config())
        router.budget.max_tokens_per_turn = 1
        with self.assertRaises(BudgetExceeded):
            router.chat(ChatRequest(messages=[Message(role="user", content="很长的一句话")]))

    def test_circuit_breaker(self):
        router = ModelRouter(self._config())
        for _ in range(3):
            router.breaker.record_failure("remote")
        self.assertFalse(router.breaker.allow("remote"))


class _FakeProvider:
    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def available(self):
        return True

    def capabilities(self):
        return ModelCaps(json_schema=False)

    def chat(self, req):
        from easy_ai.models import ChatResponse, Usage

        text = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return ChatResponse(message=Message(role="assistant", content=text), usage=Usage(1, 1))


class TestStructured(unittest.TestCase):
    schema = {
        "type": "object",
        "required": ["name"],
        "properties": {"name": {"type": "string"}},
    }

    def test_mock_native_json(self):
        data = generate_json(MockProvider(), self.schema, [Message(role="user", content="x")])
        self.assertEqual(data, {"name": ""})

    def test_repair_loop(self):
        provider = _FakeProvider(["不是 JSON", '{"name": "ok"}'])
        data = generate_json(provider, self.schema, [Message(role="user", content="x")])
        self.assertEqual(data, {"name": "ok"})
        self.assertEqual(provider.calls, 2)

    def test_invalid_after_repair(self):
        provider = _FakeProvider(["不是 JSON", "还是不是"])
        with self.assertRaises(ProviderError):
            generate_json(provider, self.schema, [Message(role="user", content="x")], max_repair=1)


class TestToolCall(unittest.TestCase):
    def test_to_openai_tools(self):
        class Spec:
            name = "read"
            description = "读文件"
            parameters = {"type": "object", "properties": {"path": {"type": "string"}}}

        tools = to_openai_tools([Spec()])
        self.assertEqual(tools[0]["function"]["name"], "read")

    def test_parse_and_accumulate(self):
        calls = parse_tool_calls([{"id": "c1", "function": {"name": "read", "arguments": '{"path": "a"}'}}])
        self.assertEqual(calls[0].arguments["path"], "a")

        accumulator = ToolCallAccumulator()
        accumulator.feed([{"index": 0, "id": "c1", "function": {"name": "read", "arguments": '{"path"'}}])
        accumulator.feed([{"index": 0, "function": {"arguments": ': "a"}'}}])
        result = accumulator.finish()
        self.assertEqual(result[0].name, "read")
        self.assertEqual(result[0].arguments["path"], "a")


class TestModelCli(_ServerCase):
    def _config_file(self, tmp):
        path = Path(tmp) / "c.json"
        path.write_text(json.dumps({
            "models": {
                "default": "mock",
                "providers": {
                    "local-tiny": {"enabled": False},
                    "mock": {"type": "mock", "enabled": True, "prefix": "回声："},
                },
            }
        }, ensure_ascii=False), encoding="utf-8")
        return str(path)

    def test_list_and_chat(self):
        from easy_ai.interfaces.cli import dispatch
        from easy_ai.main import build_parser

        with tempfile.TemporaryDirectory() as tmp:
            config_path = self._config_file(tmp)
            parser = build_parser()
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(parser.parse_args(["model", "list", "--config", config_path, "--json"]))
            rows = json.loads(buffer.getvalue())
            self.assertTrue(any(row["name"] == "mock" and row["enabled"] for row in rows))

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(parser.parse_args([
                    "model", "chat", "--config", config_path,
                    "--provider", "mock", "--message", "你好",
                ]))
            self.assertIn("回声：你好", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
