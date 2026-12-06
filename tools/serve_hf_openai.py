#!/usr/bin/env python3
"""把本机 hf_local 模型暴露为 OpenAI 兼容端点（2026-12-06 复核 5.2 的修复）。

为什么不在 hf_local 里硬开 tools：报告 101/153/225 行与 MODEL-USAGE-GUIDE §2.4
明确「hf_local 不提供工具调用」，它固定承担 embed/rerank。要把 4B 接进
ModelPlanner 的 tool_call 闭环，正确路径是「4B → OpenAI 兼容端点 → openai_compat provider」。

本脚本是那条路径的最小实现（零第三方依赖，标准库 http.server）：
- POST /v1/chat/completions：转发给 hf_local provider，解析 Qwen 的
  `<tool_call>{"name":..,"arguments":{..}}</tool_call>` 回成 OpenAI `tool_calls`；
- POST /v1/embeddings：转发 hf_local embed provider（可选，配 --embed-dir）；
- 只监听 127.0.0.1。

用法：
    python tools/serve_hf_openai.py --model-dir <4B 快照> --port 8010
    # 然后：peasy config set models.providers.local4b.base_url http://127.0.0.1:8010/v1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

sys.path.insert(0, "src")

_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """从 Qwen 输出里抽出 tool_calls；返回（去掉标签的正文, OpenAI 格式列表）。"""
    calls: list[dict[str, Any]] = []
    for index, match in enumerate(_TOOL_RE.finditer(text or "")):
        try:
            payload = json.loads(match.group(1))
        except (ValueError, TypeError):
            continue
        name = str(payload.get("name") or "").strip()
        if not name:
            continue
        args = payload.get("arguments", payload.get("parameters", {}))
        calls.append({
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": name,
                         "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)},
        })
    cleaned = _TOOL_RE.sub("", text or "").strip()
    return cleaned, calls


def build_handler(provider: Any, embed_provider: Any, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # 静音，避免污染 stdout
            return

        def _send(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return self._send({"error": {"message": "invalid json"}}, 400)

            if self.path.rstrip("/").endswith("/chat/completions"):
                return self._chat(payload)
            if self.path.rstrip("/").endswith("/embeddings"):
                return self._embed(payload)
            return self._send({"error": {"message": f"unknown path {self.path}"}}, 404)

        def _chat(self, payload: dict) -> None:
            from easy_ai.models.types import ChatRequest, Message

            messages = [Message(role=str(m.get("role") or "user"),
                                content=str(m.get("content") or ""),
                                tool_call_id=m.get("tool_call_id"))
                        for m in payload.get("messages") or [] if isinstance(m, dict)]
            req = ChatRequest(messages=messages,
                              temperature=float(payload.get("temperature", 0.7) or 0.7),
                              max_tokens=payload.get("max_tokens"))
            try:
                response = provider.chat(req)
            except Exception as exc:  # 端点必须把故障如实回给调用方
                return self._send({"error": {"message": f"provider error: {exc}"}}, 503)
            content, tool_calls = parse_tool_calls(response.message.content)
            message: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                message["tool_calls"] = tool_calls
            self._send({
                "id": "chatcmpl-hflocal",
                "object": "chat.completion",
                "model": payload.get("model") or model_name,
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if tool_calls else (response.finish_reason or "stop")}],
                "usage": {"prompt_tokens": response.usage.prompt_tokens,
                          "completion_tokens": response.usage.completion_tokens,
                          "total_tokens": response.usage.total_tokens},
            })

        def _embed(self, payload: dict) -> None:
            if embed_provider is None:
                return self._send({"error": {"message": "embed provider 未配置（--embed-dir）"}}, 503)
            texts = payload.get("input")
            if isinstance(texts, str):
                texts = [texts]
            if not isinstance(texts, list):
                return self._send({"error": {"message": "input 需为字符串或数组"}}, 400)
            try:
                vectors = embed_provider.embed([str(t) for t in texts])
            except Exception as exc:
                return self._send({"error": {"message": f"embed error: {exc}"}}, 503)
            self._send({"object": "list", "model": model_name,
                        "data": [{"object": "embedding", "index": i, "embedding": v}
                                 for i, v in enumerate(vectors)]})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--embed-dir", default="")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    from easy_ai.models.providers.hf_local import HFLocalProvider

    provider = HFLocalProvider({
        "mode": "chat", "model_dir": args.model_dir, "device": "auto",
        "dtype": args.dtype, "max_new_tokens": args.max_new_tokens,
    })
    embed_provider = None
    if args.embed_dir:
        embed_provider = HFLocalProvider({"mode": "embed", "model_dir": args.embed_dir,
                                          "device": "auto", "dtype": args.dtype})
    if not provider.available():
        print(f"模型目录不可用：{args.model_dir}", file=sys.stderr)
        return 2

    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 build_handler(provider, embed_provider, "hf-local-4b"))
    print(f"listening on http://127.0.0.1:{args.port}/v1  (model_dir={args.model_dir})", flush=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        thread.join()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
