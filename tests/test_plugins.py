"""插件：发现不 import、加载要信任、本地目录兜底、CLI 三条命令。"""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel import Config
from easy_ai.kernel.errors import ContractError
from easy_ai.plugins import GROUP, PluginRegistry, registry_from_config
from easy_ai.plugins.discovery import PluginInfo


class _FakeDist:
    name = "demo-dist"
    version = "1.2.3"


class _FakeEntryPoint:
    def __init__(self, name: str, value: str) -> None:
        self.name = name
        self.value = value
        self.group = GROUP
        self.dist = _FakeDist()


class DiscoveryTests(unittest.TestCase):
    def test_discover_does_not_import(self):
        registry = PluginRegistry()
        with mock.patch(
            "easy_ai.plugins.discovery.metadata.entry_points",
            return_value=[_FakeEntryPoint("ghost", "no_such_module_xyz:PLUGIN")],
        ):
            rows = registry.discover()
        self.assertEqual([row.name for row in rows], ["ghost"])
        self.assertEqual(rows[0].version, "1.2.3")
        self.assertNotIn("no_such_module_xyz", sys.modules)

    def test_load_requires_trust(self):
        registry = PluginRegistry()
        with mock.patch(
            "easy_ai.plugins.discovery.metadata.entry_points",
            return_value=[_FakeEntryPoint("x", "builtins:repr")],
        ):
            registry.discover()
            with self.assertRaises(ContractError):
                registry.load("x")
            self.assertIsNotNone(registry.load("x", trust=True))

    def test_allowlist(self):
        registry = PluginRegistry(allow=["x"])
        with mock.patch(
            "easy_ai.plugins.discovery.metadata.entry_points",
            return_value=[_FakeEntryPoint("x", "builtins:repr"), _FakeEntryPoint("y", "builtins:repr")],
        ):
            registry.discover()
            self.assertIsNotNone(registry.load("x"))
            with self.assertRaises(ContractError):
                registry.load("y")

    def test_unknown_plugin(self):
        with self.assertRaises(ContractError):
            PluginRegistry().load("nope", trust=True)

    def test_bad_entry_point_records_error(self):
        registry = PluginRegistry()
        with mock.patch(
            "easy_ai.plugins.discovery.metadata.entry_points",
            return_value=[_FakeEntryPoint("ghost", "no_such_module_xyz:PLUGIN")],
        ):
            registry.discover()
            with self.assertRaises(ContractError):
                registry.load("ghost", trust=True)
        self.assertIn("导入失败", registry.get("ghost").error)


class LocalPluginTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "hello.py").write_text(
            "CALLED = []\n\n"
            "class Plugin:\n"
            "    name = 'hello'\n"
            "    def register(self, ctx):\n"
            "        CALLED.append('register')\n"
            "        if ctx is not None:\n"
            "            ctx.register('tools', 'hello')\n\n"
            "PLUGIN = Plugin()\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_discover_local(self):
        registry = PluginRegistry(paths=[str(self.root)])
        rows = registry.discover()
        self.assertEqual([row.name for row in rows], ["hello"])
        self.assertEqual(rows[0].source, "local")

    def test_load_local_calls_register(self):
        registry = PluginRegistry(paths=[str(self.root)], trust=True)
        target = registry.load("hello")
        self.assertEqual(type(target).__name__, "Plugin")
        module = sys.modules[f"peasy_plugin_hello"]
        self.assertEqual(module.CALLED, ["register"])
        sys.modules.pop("peasy_plugin_hello", None)

    def test_load_by_filename_fallback(self):
        registry = PluginRegistry(paths=[str(self.root)], trust=True)
        registry.discover()
        registry._infos.pop("hello", None)  # 模拟「未发现但文件在」
        target = registry.load("hello")
        self.assertIsNotNone(target)
        sys.modules.pop("peasy_plugin_hello", None)


class ConfigTests(unittest.TestCase):
    def test_registry_from_config(self):
        config = Config.load(overrides={"plugins": {"allow": ["a"], "paths": ["p1"], "discovery": False}})
        registry = registry_from_config(config)
        self.assertEqual(registry.allow, ["a"])
        self.assertEqual([str(item) for item in registry.paths], ["p1"])
        self.assertFalse(registry.trust)

    def test_discovery_flag_enables_trust(self):
        config = Config.load(overrides={"plugins": {"discovery": True}})
        self.assertTrue(registry_from_config(config).trust)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "demo.py").write_text(
            "class Plugin:\n"
            "    name = 'demo'\n"
            "    def register(self, ctx):\n"
            "        if ctx is not None:\n"
            "            ctx.register('tools', 'demo')\n\n"
            "PLUGIN = Plugin()\n",
            encoding="utf-8",
        )
        self.config = self.root / "c.json"
        self.config.write_text(
            '{"plugins": {"paths": ["' + str(self.root).replace("\\", "/") + '"]}}', encoding="utf-8"
        )

    def tearDown(self):
        self.tmp.cleanup()
        sys.modules.pop("peasy_plugin_demo", None)

    def _run(self, argv):
        import argparse

        from easy_ai.interfaces.cli import add_subparsers, dispatch

        parser = argparse.ArgumentParser(prog="peasy-ai")
        add_subparsers(parser.add_subparsers(dest="command"))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            dispatch(parser.parse_args(argv))
        return buffer.getvalue()

    def test_list(self):
        output = self._run(["plugin", "list", "--config", str(self.config)])
        self.assertIn("demo", output)

    def test_load_denied(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run(["plugin", "load", "demo", "--config", str(self.config)])
        self.assertEqual(ctx.exception.code, 1)

    def test_load_trusted(self):
        output = self._run(["plugin", "load", "demo", "--trust", "--config", str(self.config)])
        self.assertIn("已加载 demo", output)
        self.assertIn("tools:demo", output)


if __name__ == "__main__":
    unittest.main()
