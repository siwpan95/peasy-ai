"""CLI 面：新命令可发现，doctor/config 可用，桩命令明确退出。"""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.interfaces.cli import dispatch
from easy_ai.main import build_parser


class TestCliSurface(unittest.TestCase):
    def setUp(self):
        self.parser = build_parser()

    def test_new_commands_registered(self):
        help_text = self.parser.format_help()
        for command in (
            "doctor", "init", "config", "run", "agent", "serve", "tool", "mcp",
            "index", "memory", "eval", "trace", "plugin", "model", "quality",
        ):
            self.assertIn(command, help_text)

    def test_doctor_dispatch(self):
        args = self.parser.parse_args(["doctor", "--json"])
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            handled = dispatch(args)
        self.assertTrue(handled)
        report = json.loads(buffer.getvalue())
        from easy_ai._version import VERSION as _V
        self.assertEqual(report["version"], _V)
        self.assertIn("capabilities", report)

    def test_config_validate(self):
        args = self.parser.parse_args(["config", "validate"])
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            handled = dispatch(args)
        self.assertTrue(handled)
        self.assertIn("结果：0 错误", buffer.getvalue())

    def test_stub_exits_two(self):
        args = self.parser.parse_args(["plugin"])
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                dispatch(args)
        self.assertEqual(raised.exception.code, 2)

    def test_config_show_is_json(self):
        args = self.parser.parse_args(["config", "show"])
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            dispatch(args)
        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["schema_version"], "2.0")


if __name__ == "__main__":
    unittest.main()
