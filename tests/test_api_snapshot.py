"""旧 API 快照：2.0 骨架不得破坏 1.x 的公开入口。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import easy_ai
from easy_ai.kernel.version import check_pyproject


class TestApiSnapshot(unittest.TestCase):
    def test_lazy_exports_exist(self):
        self.assertTrue(callable(easy_ai.AICore))
        self.assertTrue(callable(easy_ai.create))
        self.assertTrue(callable(easy_ai.from_dict))
        self.assertTrue(callable(easy_ai.ConfigLoader))
        self.assertTrue(callable(easy_ai.MemoryStore))
        self.assertTrue(callable(easy_ai.ResponsePipeline))
        self.assertTrue(callable(easy_ai.SessionManager))
        self.assertTrue(callable(easy_ai.IntentClassifier))
        self.assertTrue(callable(easy_ai.Runtime))

    def test_legacy_flow_still_works(self):
        ai = easy_ai.create()
        self.assertTrue(ai.respond("你好"))
        ai.learn("测试问题", "测试答案")
        self.assertEqual(ai.respond("测试问题"), "测试答案")

    def test_version_aligned(self):
        self.assertEqual(easy_ai.__version__, easy_ai._version.VERSION)
        self.assertEqual(easy_ai.__api_version__, "2.0")
        ok, message = check_pyproject()
        self.assertTrue(ok, message)

    def test_all_exports_resolve(self):
        for name in easy_ai.__all__:
            self.assertTrue(hasattr(easy_ai, name), name)


if __name__ == "__main__":
    unittest.main()
