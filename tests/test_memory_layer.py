"""记忆层：JSON/SQLite store、语义有效期、巩固、隐私、旧数据迁移、CLI。"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel import Config
from easy_ai.memory import (
    JsonMemoryStore,
    MemoryItem,
    MemoryManager,
    SqliteMemoryStore,
    WorkingMemory,
    utc_now,
)


class TestStores(unittest.TestCase):
    def test_json_roundtrip_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            store = JsonMemoryStore({"path": str(path)})
            item = MemoryItem(kind="episodic", text="今天聊了颜色", scope="u1", confidence=0.7)
            store.write(item)
            reopened = JsonMemoryStore({"path": str(path)})
            self.assertEqual(reopened.get(item.id).text, "今天聊了颜色")
            self.assertEqual(reopened.search("颜色", kind="episodic")[0].id, item.id)
            self.assertEqual(reopened.search("颜色", scope="other"), [])
            self.assertEqual(reopened.forget({"ids": [item.id]}), 1)
            self.assertEqual(reopened.count(), 0)

    def test_sqlite_roundtrip_and_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.sqlite3"
            store = SqliteMemoryStore({"path": str(path)})
            first = MemoryItem(kind="semantic", text="a", subject="u", predicate="likes", object="blue")
            second = MemoryItem(kind="semantic", text="b", subject="u", predicate="likes", object="red")
            store.write(first)
            store.write(second)
            self.assertEqual(store.count("semantic"), 2)
            self.assertEqual(store.get(first.id).object, "blue")
            self.assertEqual(store.forget({"kind": "semantic"}), 2)
            self.assertEqual(store.count(), 0)
            store.close()


class TestSemantic(unittest.TestCase):
    def test_conflict_invalidates_old_fact(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = MemoryManager(JsonMemoryStore({"path": str(Path(tmp) / "m.json")}))
            old = manager.write_fact("用户", "喜欢", "蓝色", scope="u1")
            new = manager.write_fact("用户", "喜欢", "红色", scope="u1")
            current = manager.semantic.query(subject="用户", predicate="喜欢", scope="u1", at=utc_now())
            self.assertEqual([item.object for item in current], ["红色"])
            stored_old = manager.store.get(old.id)
            self.assertIsNotNone(stored_old.valid_to)
            self.assertIsNone(manager.store.get(new.id).valid_to)
            self.assertFalse(stored_old.is_current(utc_now()))

    def test_same_value_reinforces(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = MemoryManager(JsonMemoryStore({"path": str(Path(tmp) / "m.json")}))
            first = manager.write_fact("用户", "喜欢", "蓝色", confidence=0.8)
            again = manager.write_fact("用户", "喜欢", "蓝色")
            self.assertEqual(first.id, again.id)
            self.assertGreaterEqual(again.confidence, 0.85)

    def test_invalidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = MemoryManager(JsonMemoryStore({"path": str(Path(tmp) / "m.json")}))
            fact = manager.write_fact("用户", "住在", "北京")
            self.assertTrue(manager.semantic.invalidate(fact.id))
            self.assertEqual(manager.semantic.query(subject="用户", at=utc_now()), [])


class TestWorkingMemory(unittest.TestCase):
    def test_compact_to_budget(self):
        memory = WorkingMemory(max_tokens=20)
        memory.add("task", "这是一段很长很长的任务描述" * 20)
        memory.pin("system", "系统提示")
        removed = memory.compact()
        self.assertGreater(removed, 0)
        self.assertIn("系统提示", memory.render())
        self.assertLessEqual(memory.usage(), 20)


class TestConsolidate(unittest.TestCase):
    def test_dedupe_and_decay(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = MemoryManager(JsonMemoryStore({"path": str(Path(tmp) / "m.json")}))
            manager.write_episode("重复内容", scope="u1")
            manager.write_episode("重复内容", scope="u1")
            fact = manager.write_fact("用户", "喜欢", "蓝色", scope="u1")
            fact.created_at = "2020-01-01T00:00:00Z"
            manager.store.write(fact)
            result = manager.consolidate(scope="u1")
            self.assertEqual(result["deduped"], 1)
            self.assertEqual(result["decayed"], 1)
            self.assertEqual(len(manager.episodic.timeline("u1")), 1)


class TestLegacyAndPrivacy(unittest.TestCase):
    def test_import_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "legacy.json"
            legacy.write_text(json.dumps({
                "memories": {"你喜欢的颜色": ["蓝色", "红色"]},
                "sessions": {"s1": [["你好", "你好呀"]]},
            }, ensure_ascii=False), encoding="utf-8")
            manager = MemoryManager(JsonMemoryStore({"path": str(Path(tmp) / "m.json")}))
            result = manager.import_legacy(str(legacy))
            self.assertEqual(result, {"facts": 0, "episodes": 3})
            self.assertEqual(len(manager.episodic.timeline("legacy")), 2)
            self.assertEqual(len(manager.episodic.timeline("s1")), 1)

    def test_forget_writes_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = Path(tmp) / "audit.jsonl"
            store = JsonMemoryStore({"path": str(Path(tmp) / "m.json")})
            manager = MemoryManager(store, {"memory": {"audit": {"path": str(audit)}}})
            manager.write_episode("要删的", scope="u1")
            count = manager.forget({"kind": "episodic"})
            self.assertEqual(count, 1)
            row = json.loads(audit.read_text(encoding="utf-8").strip())
            self.assertEqual(row["action"], "forget")
            self.assertNotIn("要删的", json.dumps(row, ensure_ascii=False))

    def test_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = MemoryManager(JsonMemoryStore({"path": str(Path(tmp) / "m.json")}))
            item = manager.write_episode("旧事件", scope="u1")
            item.created_at = "2020-01-01T00:00:00Z"
            manager.store.write(item)
            self.assertEqual(manager.privacy.retention(30), 1)


class TestMemoryCli(unittest.TestCase):
    def _config(self, tmp):
        path = Path(tmp) / "c.json"
        path.write_text(json.dumps({
            "memory": {"store": {"backend": "json", "path": str(Path(tmp) / "m.json")}}
        }), encoding="utf-8")
        return str(path)

    def test_list_search_stats_forget(self):
        from easy_ai.interfaces.cli import dispatch
        from easy_ai.main import build_parser

        with tempfile.TemporaryDirectory() as tmp:
            config_path = self._config(tmp)
            config = Config.load(config_path)
            manager = MemoryManager.from_config(config)
            manager.write_episode("测试记忆", scope="u1")

            parser = build_parser()
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(parser.parse_args(["memory", "list", "--config", config_path, "--json"]))
            rows = json.loads(buffer.getvalue())
            self.assertEqual(rows[0]["text"], "测试记忆")

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(parser.parse_args(["memory", "stats", "--config", config_path, "--json"]))
            self.assertEqual(json.loads(buffer.getvalue())["count"], 1)

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                with self.assertRaises(SystemExit) as raised:
                    dispatch(parser.parse_args(["memory", "forget", "--config", config_path, "--kind", "episodic"]))
            self.assertEqual(raised.exception.code, 2)

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(parser.parse_args([
                    "memory", "forget", "--config", config_path, "--kind", "episodic", "--yes",
                ]))
            self.assertIn("已删除 1 条", buffer.getvalue())

    def test_import_legacy_cli(self):
        from easy_ai.interfaces.cli import dispatch
        from easy_ai.main import build_parser

        with tempfile.TemporaryDirectory() as tmp:
            config_path = self._config(tmp)
            legacy = Path(tmp) / "legacy.json"
            legacy.write_text(json.dumps({"memories": {"q": ["a"]}, "sessions": {}}), encoding="utf-8")
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(build_parser().parse_args([
                    "memory", "import-legacy", str(legacy), "--config", config_path,
                ]))
            self.assertIn('"episodes": 1', buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
