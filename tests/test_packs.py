"""领域包：清单校验、加载器、第三方注册、旧路径别名、统一 review()。

别名部分是 P8 的核心承诺：1.x 的 `easy_ai.ai.*` / `easy_ai.engine.*` /
`easy_ai.trpg.*` / `easy_ai.paotuan.*` 必须还能 import，且拿到的**是同一批对象**
（否则 isinstance 与 pickle 会在两条路径间打架）。
"""

import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel.errors import ContractError
from easy_ai.packs import BUILTIN_MANIFESTS, PackLoader, PackManifest, builtin_loader
from easy_ai.packs.quality import review


class ManifestTests(unittest.TestCase):
    def test_defaults_and_compat_view(self):
        manifest = PackManifest(name="dummy")
        self.assertEqual(manifest.kind, "other")
        self.assertEqual(manifest.api, "2.0")
        legacy = PackManifest.from_dict({"name": "narrative", "version": "2.0.0", "provides": ["start"]})
        self.assertEqual(legacy.provides, ["start"])
        self.assertEqual(legacy.api, "2.0")

    def test_invalid(self):
        for payload in (
            {"name": "Bad Name", "entry": "x"},
            {"name": "ok", "version": "1.0", "entry": "x"},
            {"name": "ok", "kind": "weird", "entry": "x"},
            {"name": "ok", "entry": "not a module path"},
        ):
            with self.assertRaises(ContractError):
                PackManifest.from_dict(payload)

    def test_load_from_file(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "pack.json"
        path.write_text(
            json.dumps({"name": "demo", "version": "1.2.3", "kind": "tool", "entry": "demo_pack"}),
            encoding="utf-8",
        )
        manifest = PackManifest.load(path)
        self.assertEqual(manifest.version, "1.2.3")

    def test_schema_file_matches_manifest(self):
        from easy_ai.packs.manifest import KINDS

        schema_path = Path(__file__).resolve().parents[1] / "schema" / "pack.schema.json"
        payload = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["required"], ["schema", "name", "version", "kind", "entry"])
        self.assertEqual(sorted(payload["properties"]["kind"]["enum"]), sorted(KINDS))
        self.assertEqual(payload["properties"]["schema"]["const"], PackManifest(name="x1").schema)


class LoaderTests(unittest.TestCase):
    def test_builtin_packs_load(self):
        loader = builtin_loader()
        rows = {row["name"] for row in loader.describe()}
        self.assertEqual(rows, {"quality", "narrative", "trpg"})
        loaded = loader.load_all()
        self.assertTrue(all(item.module is not None for item in loaded), [item.to_dict() for item in loaded])
        self.assertTrue(all(not item.setup_error for item in loaded))

    def test_quality_pack_capabilities(self):
        module = builtin_loader().load("quality").module
        self.assertTrue(callable(getattr(module, "review", None)))
        self.assertTrue(hasattr(module, "NeuralIntentClassifier"))
        self.assertIn("classify", module.MANIFEST["capabilities"])

    def test_third_party_pack_registers(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "demo_pack.py").write_text(
            "CALLED = []\n\n"
            "def setup(loader):\n"
            "    CALLED.append(loader.describe())\n\n"
            "def hello():\n"
            "    return 'hi'\n",
            encoding="utf-8",
        )
        (root / "pack.json").write_text(
            json.dumps(
                {
                    "schema": "peasy.pack/v1",
                    "name": "demo",
                    "version": "0.1.0",
                    "kind": "tool",
                    "entry": "demo_pack",
                    "capabilities": ["hello"],
                }
            ),
            encoding="utf-8",
        )
        sys.path.insert(0, str(root))
        try:
            loader = PackLoader()
            loaded = loader.load_path(root)
            self.assertIsNotNone(loaded.module)
            self.assertEqual(loaded.module.hello(), "hi")
            self.assertTrue(loaded.module.CALLED, "setup 应被调用")
            self.assertEqual(loader.get("demo").version, "0.1.0")
        finally:
            sys.path.remove(str(root))
            sys.modules.pop("demo_pack", None)

    def test_allow_and_deny(self):
        with self.assertRaises(ContractError):
            PackLoader(deny=["quality"]).register(BUILTIN_MANIFESTS[0])
        with self.assertRaises(ContractError):
            PackLoader(allow=["narrative"]).register(BUILTIN_MANIFESTS[0])
        PackLoader(allow=["quality"]).register(BUILTIN_MANIFESTS[0])

    def test_version_conflict(self):
        loader = PackLoader()
        loader.register({"name": "pkgx", "version": "1.0.0", "entry": "pkgx"})
        with self.assertRaises(ContractError):
            loader.register({"name": "pkgx", "version": "2.0.0", "entry": "pkgx"})

    def test_missing_entry_is_recorded_not_raised(self):
        loader = PackLoader()
        loaded = loader._import(PackManifest(name="ghost", entry="no_such_module_xyz"))
        self.assertIsNone(loaded.module)
        self.assertIn("导入失败", loaded.setup_error)


class AliasTests(unittest.TestCase):
    def test_quality_alias_identity(self):
        import easy_ai.ai.decision as old_decision
        import easy_ai.ai.neural as old_neural
        import easy_ai.packs.quality.decision as new_decision
        import easy_ai.packs.quality.neural as new_neural

        self.assertIs(old_neural.NeuralIntentClassifier, new_neural.NeuralIntentClassifier)
        self.assertIs(old_decision.decide, new_decision.decide)

    def test_narrative_alias_identity(self):
        from easy_ai.engine.core import NarrativeEngine as Old
        from easy_ai.packs.narrative.core import NarrativeEngine as New

        self.assertIs(Old, New)

    def test_trpg_and_paotuan_alias_identity(self):
        from easy_ai.packs.trpg.paotuan.core.character import Character as NewCharacter
        from easy_ai.packs.trpg.tools import DiceRoller as NewDice
        from easy_ai.paotuan.core.character import Character as OldCharacter
        from easy_ai.trpg.tools import DiceRoller as OldDice

        self.assertIs(OldDice, NewDice)
        self.assertIs(OldCharacter, NewCharacter)

    def test_old_pickle_path_resolves(self):
        # 1.x 的 pickle 里记的是 easy_ai.ai.neural.NeuralIntentClassifier；
        # 构造等价 GLOBAL 引用，确认别名能解析到同一个类
        blob = b"c" + b"easy_ai.ai.neural" + b"\n" + b"NeuralIntentClassifier" + b"\n."
        cls = pickle.loads(blob)
        from easy_ai.packs.quality.neural import NeuralIntentClassifier

        self.assertIs(cls, NeuralIntentClassifier)

    def test_trpg_dice_behaviour(self):
        from easy_ai.trpg.tools import DiceRoller

        # roll 返回 (total, rolls, desc)
        total, rolls, _desc = DiceRoller.roll("3d6")
        self.assertEqual(len(rolls), 3)
        self.assertEqual(total, sum(rolls))
        self.assertTrue(all(1 <= value <= 6 for value in rolls))


class ReviewTests(unittest.TestCase):
    def test_rule_reject(self):
        payload = review("太短")
        self.assertEqual(payload["action"], "reject")
        self.assertEqual(payload["label"], "bad")
        self.assertTrue(payload["rule_reject"])

    def test_no_classifier_escalates(self):
        payload = review("春天来了，院子里的玉兰开得很安静。风一过，花瓣落在石阶上。")
        self.assertEqual(payload["action"], "escalate")
        self.assertEqual(payload["label"], "unknown")

    def test_with_fake_classifier(self):
        class Fake:
            def classify(self, text):
                return "good", 0.92

        payload = review("春天来了，院子里的玉兰开得很安静。风一过，花瓣落在石阶上。", classifier=Fake())
        self.assertEqual(payload["label"], "good")
        self.assertEqual(payload["role"], "accept")
        self.assertIn(payload["action"], ("fast_accept", "review"))


if __name__ == "__main__":
    unittest.main()
