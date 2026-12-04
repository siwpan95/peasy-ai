"""配置 v2：默认值 / 迁移 / 环境变量 / 校验 / 解释 / 往返。"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel import Config, DEFAULTS


class TestConfigV2(unittest.TestCase):
    def test_defaults_all_features_off(self):
        config = Config.load()
        self.assertEqual(config.get("schema_version"), "2.0")
        self.assertTrue(all(value is False for value in config.get("features").values()))

    def test_v1_migration_keeps_legacy_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v1.json"
            path.write_text(
                json.dumps({"name": "old", "rules": [{"pattern": "hi", "responses": ["yo"]}]},
                           ensure_ascii=False),
                encoding="utf-8",
            )
            config = Config.load(str(path))
            self.assertEqual(config.get("schema_version"), "2.0")
            self.assertEqual(config.get("rules")[0]["pattern"], "hi")
            self.assertIn("features", config.data)

    def test_env_override(self):
        with mock.patch.dict(os.environ, {
            "PEASY__MODELS__DEFAULT": "ollama",
            "PEASY__FEATURES__LLM": "true",
        }, clear=False):
            config = Config.load()
            self.assertEqual(config.get("models.default"), "ollama")
            self.assertIs(config.get("features.llm"), True)

    def test_explicit_override_wins_over_env(self):
        with mock.patch.dict(os.environ, {"PEASY__MODELS__DEFAULT": "env"}, clear=False):
            config = Config.load(overrides={"models": {"default": "explicit"}})
            self.assertEqual(config.get("models.default"), "explicit")

    def test_validate_catches_bad_port(self):
        config = Config.load(overrides={"server": {"port": 70000}})
        result = config.validate()
        self.assertFalse(result.ok)
        self.assertTrue(any("server.port" in error for error in result.errors))

    def test_unknown_key_warns(self):
        config = Config.load(overrides={"mystery": 1})
        result = config.validate()
        self.assertTrue(any("mystery" in warning for warning in result.warnings))

    def test_explain_reports_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps({"models": {"default": "mine"}}), encoding="utf-8")
            config = Config.load(str(path))
            info = config.explain("models.default")
            self.assertEqual(info["value"], "mine")
            self.assertIn("c.json", info["source"])

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            Config.load(overrides={"features": {"rag": True}}).save(str(path))
            reloaded = Config.load(str(path))
            self.assertTrue(reloaded.get("features.rag"))

    def test_secret_resolution(self):
        with mock.patch.dict(os.environ, {"MY_TOKEN": "s3cr3t"}, clear=False):
            self.assertEqual(Config.resolve_secret("${env:MY_TOKEN}"), "s3cr3t")
            self.assertEqual(Config.resolve_secret("plain"), "plain")
            self.assertEqual(Config.resolve_secret("${env:NOT_SET}"), "")

    def test_schema_covers_defaults(self):
        schema_path = Path(__file__).resolve().parents[1] / "schema" / "config.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        for key in DEFAULTS:
            self.assertIn(key, schema["properties"], f"schema 缺少配置段：{key}")


if __name__ == "__main__":
    unittest.main()
