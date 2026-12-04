"""行动层：路径沙箱、注入拦截、SSRF、审批令牌、权限策略、执行器、CLI。

安全用例按攻击面分组，每组都有「该拦住」与「不该误伤」两侧，
避免出现「全部拒绝所以全绿」的假安全。
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.actions import (
    ApprovalManager,
    DiceTool,
    FunctionTool,
    HttpGetTool,
    MathTool,
    PathSandbox,
    PermissionEngine,
    ReadFileTool,
    SubprocessSandbox,
    TimeNowTool,
    ToolContext,
    ToolExecutor,
    ToolRegistry,
    args_digest,
    build_registry,
    build_schema,
    safe_eval,
    scrub_env,
    validate_args,
)
from easy_ai.actions.builtin import build_builtin_tools
from easy_ai.actions.netguard import check_redirect, check_url
from easy_ai.actions.permissions import PermissionEngine as _PE  # noqa: F401
from easy_ai.kernel import Config
from easy_ai.kernel.errors import (
    ApprovalRequired,
    ContractError,
    FeatureDisabled,
    PolicyDenied,
    ToolError,
)
from easy_ai.kernel.errors import ToolError as _ToolError  # noqa: F401


def _config(overrides=None) -> Config:
    base = {
        "tools": {"enabled": True},
        "runtime": {"data_dir": tempfile.mkdtemp(prefix="peasy-tool-")},
    }
    for key, value in (overrides or {}).items():
        base[key] = value
    return Config.load(overrides=base)


class _Handler(BaseHTTPRequestHandler):
    body = "ok-body"

    def do_GET(self):  # noqa: N802
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data")
            self.end_headers()
            return
        payload = self.body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # 静默
        pass


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "notes").mkdir()
        (self.root / "notes" / "a.txt").write_text("你好 sandbox", encoding="utf-8")
        (self.root / "bin.dat").write_bytes(b"\x00\x01\x02binary")
        (self.root / "big.txt").write_text("x" * 5000, encoding="utf-8")
        self.sandbox = PathSandbox(self.root, max_bytes=4096)

    def tearDown(self):
        self.tmp.cleanup()

    def test_allows_inside(self):
        self.assertEqual(self.sandbox.read_text("notes/a.txt"), "你好 sandbox")
        self.assertTrue(str(self.sandbox.resolve("notes/../notes/a.txt")).endswith("a.txt"))

    def test_blocks_parent_escape(self):
        with self.assertRaises(PolicyDenied):
            self.sandbox.resolve("../outside.txt", must_exist=False)
        with self.assertRaises(PolicyDenied):
            self.sandbox.resolve("notes/../../outside.txt", must_exist=False)

    def test_blocks_absolute_outside(self):
        target = Path(tempfile.gettempdir()).resolve() / "peasy-outside.txt"
        with self.assertRaises(PolicyDenied):
            self.sandbox.resolve(str(target), must_exist=False)

    def test_blocks_unc_and_drive_relative(self):
        for raw in ("\\\\server\\share\\x.txt", "//server/share/x.txt"):
            with self.assertRaises(PolicyDenied):
                self.sandbox.resolve(raw, must_exist=False)
        if os.name == "nt":
            with self.assertRaises(PolicyDenied):
                self.sandbox.resolve("C:relative.txt", must_exist=False)

    def test_blocks_nul_byte(self):
        with self.assertRaises(PolicyDenied):
            self.sandbox.resolve("notes/a\x00.txt", must_exist=False)

    def test_blocks_binary_and_oversize(self):
        with self.assertRaises(PolicyDenied):
            self.sandbox.read_text("bin.dat")
        with self.assertRaises(PolicyDenied):
            self.sandbox.read_text("big.txt")

    def test_blocks_symlink_escape(self):
        link = self.root / "escape"
        try:
            os.symlink(self.root.parent, link, target_is_directory=True)
        except (OSError, NotImplementedError, AttributeError):
            self.skipTest("当前环境不支持创建符号链接")
        with self.assertRaises(PolicyDenied):
            self.sandbox.resolve("escape/whatever.txt", must_exist=False)

    def test_missing_file(self):
        with self.assertRaises(PolicyDenied):
            self.sandbox.resolve("notes/none.txt")


class InjectionTests(unittest.TestCase):
    def test_allows_arithmetic(self):
        self.assertEqual(safe_eval("1+2*3"), 7)
        self.assertAlmostEqual(safe_eval("sqrt(16)+pi"), 4 + 3.141592653589793)
        self.assertEqual(safe_eval("max(1, 5, 3)"), 5)

    def test_blocks_import_and_dunder(self):
        for expression in (
            "__import__('os').system('echo hi')",
            "open('/etc/passwd').read()",
            "(1).__class__.__mro__",
            "eval('1+1')",
            "[].__class__",
            "lambda: 1",
        ):
            with self.assertRaises(PolicyDenied, msg=expression):
                safe_eval(expression)

    def test_blocks_pow_bomb(self):
        for expression in ("9**9**9", "2**100000"):
            with self.assertRaises(PolicyDenied, msg=expression):
                safe_eval(expression)

    def test_blocks_zero_division_and_syntax(self):
        with self.assertRaises(PolicyDenied):
            safe_eval("1/0")
        with self.assertRaises(PolicyDenied):
            safe_eval("1+")

    def test_math_tool_returns_value(self):
        result = MathTool()(ToolContext(), expression="2**10")
        self.assertTrue(result.ok)
        self.assertEqual(result.data["value"], 1024)

    def test_scrub_env_drops_secrets(self):
        cleaned = scrub_env(base={"PATH": "/bin", "OPENAI_API_KEY": "sk-x", "GH_TOKEN": "t", "LANG": "C.UTF-8"})
        self.assertIn("PATH", cleaned)
        self.assertIn("LANG", cleaned)
        self.assertNotIn("OPENAI_API_KEY", cleaned)
        self.assertNotIn("GH_TOKEN", cleaned)

    def test_subprocess_requires_list(self):
        sandbox = SubprocessSandbox(Path.cwd())
        with self.assertRaises(PolicyDenied):
            sandbox.run("echo hi")

    def test_subprocess_runs_list_without_env_leak(self):
        sandbox = SubprocessSandbox(Path.cwd(), timeout_s=10)
        result = sandbox.run([sys.executable, "-c", "import os;print('S' in os.environ.get('OPENAI_API_KEY',''))"])
        self.assertEqual(result["ok"], "true")
        self.assertIn("False", result["stdout"])

    def test_subprocess_timeout(self):
        sandbox = SubprocessSandbox(Path.cwd(), timeout_s=0.3)
        result = sandbox.run([sys.executable, "-c", "import time;time.sleep(5)"])
        self.assertEqual(result["ok"], "false")
        self.assertIn("超时", result["error"])


class NetGuardTests(unittest.TestCase):
    def test_blocks_non_allowlisted_host(self):
        with self.assertRaises(PolicyDenied):
            check_url("http://example.com/", ["api.github.com"], resolve=False)

    def test_blocks_file_scheme_and_ports(self):
        with self.assertRaises(PolicyDenied):
            check_url("file:///etc/passwd", ["*"], resolve=False)
        with self.assertRaises(PolicyDenied):
            check_url("http://example.com:22/", ["example.com"], resolve=False)
        with self.assertRaises(PolicyDenied):
            check_url("http://user:pass@example.com/", ["example.com"], resolve=False)

    def test_blocks_private_and_link_local(self):
        for url in (
            "http://127.0.0.1/",
            "http://10.1.2.3/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/",
        ):
            with self.assertRaises(PolicyDenied, msg=url):
                check_url(url, ["*"], resolve=False)

    def test_allows_private_when_explicit(self):
        self.assertTrue(
            check_url("http://127.0.0.1:8080/x", ["127.0.0.1"], allow_private=True, allow_ports=(8080,), resolve=False)
        )

    def test_wildcard_subdomain(self):
        self.assertTrue(check_url("https://raw.githubusercontent.com/a", ["*.githubusercontent.com"], resolve=False))
        with self.assertRaises(PolicyDenied):
            check_url("https://githubusercontent.com.evil.com/a", ["*.githubusercontent.com"], resolve=False)

    def test_redirect_guard(self):
        ok = check_redirect("https://a.example.com/1", "https://a.example.com/2", ["*.example.com"], resolve=False)
        self.assertTrue(ok)
        with self.assertRaises(PolicyDenied):
            check_redirect("https://a.example.com/1", "http://10.0.0.1/2", ["*.example.com"], resolve=False)

    def test_http_tool_blocks_redirect_to_private(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            tool = HttpGetTool(["127.0.0.1"], allow_private=True, allow_ports=(port, 80), resolve=False, timeout_s=5)
            with self.assertRaises(PolicyDenied) as ctx:
                tool(ToolContext(), url=f"http://127.0.0.1:{port}/redirect")
            self.assertIn("169.254.169.254", ctx.exception.message)
        finally:
            server.shutdown()

    def test_http_tool_success(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            tool = HttpGetTool(["127.0.0.1"], allow_private=True, allow_ports=(port,), resolve=False, timeout_s=5)
            result = tool(ToolContext(), url=f"http://127.0.0.1:{port}/")
            self.assertTrue(result.ok, result.error)
            self.assertEqual(result.data["text"], "ok-body")
            self.assertEqual(result.data["status"], 200)
        finally:
            server.shutdown()


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.manager = ApprovalManager(
            "unit-secret", ttl_s=300, store_path=Path(self.tmp.name) / "used.json"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip(self):
        token = self.manager.issue("read_file", {"path": "a.txt"}, risk="read")
        payload = self.manager.consume(token, "read_file", {"path": "a.txt"})
        self.assertEqual(payload["t"], "read_file")

    def test_replay_rejected(self):
        token = self.manager.issue("read_file", {"path": "a.txt"})
        self.manager.consume(token, "read_file", {"path": "a.txt"})
        with self.assertRaises(ApprovalRequired) as ctx:
            self.manager.consume(token, "read_file", {"path": "a.txt"})
        self.assertEqual(ctx.exception.details["reason"], "replay")

    def test_arg_swap_rejected(self):
        token = self.manager.issue("read_file", {"path": "a.txt"})
        with self.assertRaises(ApprovalRequired) as ctx:
            self.manager.consume(token, "read_file", {"path": "C:/Windows/win.ini"})
        self.assertEqual(ctx.exception.details["reason"], "args")

    def test_other_tool_rejected(self):
        token = self.manager.issue("read_file", {"path": "a.txt"})
        with self.assertRaises(ApprovalRequired):
            self.manager.consume(token, "math_eval", {"path": "a.txt"})

    def test_tampered_signature_rejected(self):
        token = self.manager.issue("read_file", {"path": "a.txt"})
        forged = "peasy1." + token.split(".")[1] + ".AAAA"
        with self.assertRaises(ApprovalRequired) as ctx:
            self.manager.consume(forged, "read_file", {"path": "a.txt"})
        self.assertEqual(ctx.exception.details["reason"], "signature")

    def test_expired_rejected(self):
        token = self.manager.issue("read_file", {"path": "a.txt"}, ttl_s=1, now=time.time() - 60)
        with self.assertRaises(ApprovalRequired) as ctx:
            self.manager.consume(token, "read_file", {"path": "a.txt"})
        self.assertTrue("过期" in ctx.exception.message)

    def test_persisted_nonce_blocks_cross_process_replay(self):
        token = self.manager.issue("read_file", {"path": "a.txt"})
        self.manager.consume(token, "read_file", {"path": "a.txt"})
        reopened = ApprovalManager("unit-secret", ttl_s=300, store_path=self.manager.store_path)
        with self.assertRaises(ApprovalRequired):
            reopened.consume(token, "read_file", {"path": "a.txt"})


class PermissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.sandbox = PathSandbox(self.tmp.name)
        (Path(self.tmp.name) / "a.txt").write_text("x", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _spec(self, name="read_file", risk="read", parameters=None):
        return ReadFileTool.spec.__class__(
            name=name, risk=risk, parameters=parameters or {"type": "object", "properties": {}}
        )

    def test_deny_risk_by_default(self):
        engine = PermissionEngine(sandbox=self.sandbox, deny=["exec", "pay"])
        decision = engine.evaluate(self._spec(risk="exec"), {})
        self.assertEqual(decision.action, "deny")

    def test_deny_name_pattern(self):
        engine = PermissionEngine(sandbox=self.sandbox, deny=["read_*"])
        self.assertEqual(engine.evaluate(self._spec(), {}).action, "deny")

    def test_allow_list_restricts(self):
        engine = PermissionEngine(sandbox=self.sandbox, allow=["math_*"])
        self.assertEqual(engine.evaluate(self._spec(), {}).action, "deny")
        self.assertEqual(
            engine.evaluate(self._spec(name="math_eval", risk="read"), {}).action, "allow"
        )

    def test_unknown_risk_treated_as_highest(self):
        engine = PermissionEngine(sandbox=self.sandbox)
        self.assertEqual(engine.evaluate(self._spec(risk="admin"), {"path": "a.txt"}).action, "ask")

    def test_path_checked_before_run(self):
        engine = PermissionEngine(sandbox=self.sandbox)
        decision = engine.evaluate(self._spec(), {"path": "../escape.txt"})
        self.assertEqual(decision.action, "deny")
        self.assertIn("越界", decision.reason)

    def test_approval_mode_never(self):
        engine = PermissionEngine(sandbox=self.sandbox, approval_mode="never")
        self.assertEqual(engine.evaluate(self._spec(risk="exec"), {}).action, "allow")

    def test_approval_mode_always(self):
        engine = PermissionEngine(sandbox=self.sandbox, approval_mode="always")
        self.assertEqual(engine.evaluate(self._spec(risk="read"), {}).action, "ask")


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "hello.txt").write_text("hi there", encoding="utf-8")
        self.config = Config.load(
            overrides={
                "tools": {
                    "enabled": True,
                    "approval": {"mode": "ask", "min_risk": "exec"},
                    "sandbox": {"root": str(self.root)},
                },
                "runtime": {"data_dir": str(self.root / ".peasy")},
            }
        )
        self.registry = build_registry(self.config)
        self.executor = ToolExecutor.from_config(self.config, self.registry)

    def tearDown(self):
        self.tmp.cleanup()

    def test_feature_disabled_by_default(self):
        off = Config.load(overrides={"runtime": {"data_dir": str(self.root / ".peasy-off")}})
        executor = ToolExecutor.from_config(off, build_registry(off))
        with self.assertRaises(FeatureDisabled):
            executor.call("time_now", {})

    def test_call_and_metrics(self):
        result = self.executor.call("read_file", {"path": "hello.txt"})
        self.assertTrue(result.ok)
        self.assertEqual(result.data["text"], "hi there")
        self.assertIn("duration_ms", result.metrics)

    def test_unknown_tool(self):
        with self.assertRaises(ToolError):
            self.executor.call("nope", {})

    def test_bad_args_rejected(self):
        with self.assertRaises(ToolError):
            self.executor.call("read_file", {})
        with self.assertRaises(ToolError):
            self.executor.call("dice_roll", {"n": "three"})
        with self.assertRaises(ToolError):
            self.executor.call("math_eval", {"expression": "1+1", "extra": 1})

    def test_dry_run_does_not_execute(self):
        result = self.executor.call("read_file", {"path": "hello.txt"}, dry_run=True)
        self.assertTrue(result.ok)
        self.assertTrue(result.metrics["dry_run"])
        self.assertNotIn("text", result.data)

    def test_denied_by_policy(self):
        config = Config.load(
            overrides={
                "tools": {
                    "enabled": True,
                    "deny": ["read_file"],
                    "sandbox": {"root": str(self.root)},
                },
                "runtime": {"data_dir": str(self.root / ".peasy")},
            }
        )
        executor = ToolExecutor.from_config(config, build_registry(config))
        with self.assertRaises(PolicyDenied):
            executor.call("read_file", {"path": "hello.txt"})

    def test_timeout(self):
        registry = ToolRegistry()

        def slow(ctx, seconds=1.0):
            time.sleep(seconds)
            return "done"

        registry.register(
            FunctionTool(
                slow,
                name="slow",
                risk="read",
                parameters={
                    "type": "object",
                    "properties": {"seconds": {"type": "number"}},
                    "additionalProperties": False,
                },
            )
        )
        executor = ToolExecutor(
            registry,
            config=self.config,
            sandbox=PathSandbox(self.root),
            default_timeout_s=0.2,
        )
        registry.get("slow").spec = registry.get("slow").spec.__class__(
            name="slow", risk="read", timeout_s=0.2, parameters=registry.get("slow").spec.parameters
        )
        with self.assertRaises(ToolError) as ctx:
            executor.call("slow", {"seconds": 2})
        self.assertIn("超时", ctx.exception.message)

    def test_audit_written(self):
        path = self.root / "audit.jsonl"
        executor = ToolExecutor(
            self.registry,
            config=self.config,
            sandbox=PathSandbox(self.root),
            approvals=ApprovalManager("s", store_path=self.root / "used.json"),
            audit_path=str(path),
        )
        executor.call("time_now", {})
        lines = [json.loads(item) for item in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(lines[0]["tool"], "time_now")
        self.assertEqual(lines[0]["decision"], "allow")
        self.assertIn("args_digest", lines[0])

    def test_registry_duplicate(self):
        registry = ToolRegistry()
        registry.register(TimeNowTool())
        with self.assertRaises(ContractError):
            registry.register(TimeNowTool())

    def test_openai_and_mcp_schema(self):
        functions = self.registry.openai_functions()
        self.assertTrue(all(item["type"] == "function" for item in functions))
        mcp = self.registry.mcp_tools()
        names = {item["name"] for item in mcp}
        self.assertIn("math_eval", names)
        self.assertTrue(all("inputSchema" in item for item in mcp))

    def test_select_filters_risk(self):
        names = [item.spec.name for item in self.registry.select(max_risk="read")]
        self.assertIn("time_now", names)
        self.assertNotIn("http_get", names)


class SchemaTests(unittest.TestCase):
    def test_validate_required_and_type(self):
        schema = {
            "type": "object",
            "properties": {"n": {"type": "integer", "minimum": 1}},
            "required": ["n"],
            "additionalProperties": False,
        }
        self.assertEqual(validate_args(schema, {"n": 2}), [])
        self.assertTrue(validate_args(schema, {})[0].startswith("缺少必填"))
        self.assertTrue(validate_args(schema, {"n": "x"}))
        self.assertTrue(validate_args(schema, {"n": 0}))
        self.assertTrue(validate_args(schema, {"n": 1, "x": 1}))

    def test_build_schema_from_function(self):
        def handler(ctx, name: str, times: int = 1, flag: bool = False):
            return name * times

        schema = build_schema(handler)
        self.assertEqual(schema["required"], ["name"])
        self.assertEqual(schema["properties"]["times"]["type"], "integer")
        self.assertEqual(schema["properties"]["flag"]["type"], "boolean")
        self.assertNotIn("ctx", schema["properties"])

    def test_function_tool_runs(self):
        def add(ctx, a: int, b: int = 1):
            return a + b

        wrapped = FunctionTool(add, name="add", risk="read")
        self.assertEqual(wrapped(ToolContext(), a=1, b=2).data, 3)

    def test_builtin_set_complete(self):
        tools = build_builtin_tools(["example.com"])
        self.assertEqual(
            sorted(item.spec.name for item in tools),
            ["dice_roll", "http_get", "math_eval", "read_file", "time_now"],
        )
        self.assertEqual({item.spec.risk for item in tools} >= {"read", "net"}, True)

    def test_dice_tool_deterministic_with_seed(self):
        first = DiceTool()(ToolContext(), n=3, sides=6, seed=42).data["rolls"]
        second = DiceTool()(ToolContext(), n=3, sides=6, seed=42).data["rolls"]
        self.assertEqual(first, second)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "a.txt").write_text("cli-file", encoding="utf-8")
        self.config_path = self.root / "c.json"
        self.config_path.write_text(
            json.dumps(
                {
                    "tools": {
                        "enabled": True,
                        "allow_hosts": ["example.com"],
                        "approval": {"mode": "ask", "min_risk": "exec"},
                        "sandbox": {"root": str(self.root)},
                    },
                    "runtime": {"data_dir": str(self.root / ".peasy")},
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _parser(self):
        from easy_ai.interfaces.cli import add_subparsers

        import argparse

        class _Holder:
            pass

        holder = _Holder()
        holder.add_subparsers = None
        parser = argparse.ArgumentParser(prog="peasy-ai")
        sub = parser.add_subparsers(dest="command")
        add_subparsers(sub)
        return parser

    def _run(self, argv):
        from easy_ai.interfaces.cli import dispatch

        parser = self._parser()
        args = parser.parse_args(argv)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            dispatch(args)
        return buffer.getvalue()

    def test_tool_list(self):
        output = self._run(["tool", "list", "--config", str(self.config_path)])
        self.assertIn("math_eval", output)
        self.assertIn("read_file", output)

    def test_tool_schema_json(self):
        output = self._run(["tool", "schema", "math_eval", "--config", str(self.config_path)])
        payload = json.loads(output)
        self.assertEqual(payload["function"]["name"], "math_eval")

    def test_tool_call_and_approve_flow(self):
        output = self._run(
            ["tool", "call", "read_file", "--args", '{"path":"a.txt"}', "--config", str(self.config_path)]
        )
        self.assertIn("cli-file", output)

        # 网络工具默认需要审批：先无令牌失败，再签发令牌成功受限
        with self.assertRaises(SystemExit):
            self._run(
                [
                    "tool",
                    "call",
                    "http_get",
                    "--args",
                    '{"url":"https://example.com/"}',
                    "--config",
                    str(self.config_path),
                ]
            )
        token = self._run(
            [
                "tool",
                "approve",
                "http_get",
                "--args",
                '{"url":"https://example.com/"}',
                "--config",
                str(self.config_path),
            ]
        ).strip()
        self.assertTrue(token.startswith("peasy1."))

    def test_tool_call_with_approval_end_to_end(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            config_path = self.root / "net.json"
            config_path.write_text(
                json.dumps(
                    {
                        "tools": {
                            "enabled": True,
                            "allow_hosts": ["127.0.0.1"],
                            "allow_private_hosts": True,
                            "allow_ports": [port],
                            "approval": {"mode": "ask", "min_risk": "exec"},
                        },
                        "runtime": {"data_dir": str(self.root / ".peasy-net")},
                    }
                ),
                encoding="utf-8",
            )
            payload = json.dumps({"url": f"http://127.0.0.1:{port}/"})
            token = self._run(
                ["tool", "approve", "http_get", "--args", payload, "--config", str(config_path)]
            ).strip()
            self.assertTrue(token.startswith("peasy1."))
            output = self._run(
                [
                    "tool",
                    "call",
                    "http_get",
                    "--args",
                    payload,
                    "--approval",
                    token,
                    "--config",
                    str(config_path),
                ]
            )
            self.assertIn("ok-body", output)
            # 同一令牌再跑一次：重放必须被拒
            with self.assertRaises(SystemExit):
                self._run(
                    [
                        "tool",
                        "call",
                        "http_get",
                        "--args",
                        payload,
                        "--approval",
                        token,
                        "--config",
                        str(config_path),
                    ]
                )
        finally:
            server.shutdown()

    def test_tool_call_denied_path(self):
        with self.assertRaises(SystemExit):
            self._run(
                [
                    "tool",
                    "call",
                    "read_file",
                    "--args",
                    '{"path":"../nope.txt"}',
                    "--config",
                    str(self.config_path),
                ]
            )


if __name__ == "__main__":
    unittest.main()
