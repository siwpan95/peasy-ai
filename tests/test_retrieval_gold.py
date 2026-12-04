"""检索金标回归：30 题夹具，Recall@5 不得低于 0.9。"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestRetrievalGold(unittest.TestCase):
    def test_gold_baseline(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "eval_retrieval.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["queries"], 30)
        self.assertGreaterEqual(data["recall@5"], 0.9)
        self.assertGreaterEqual(data["mrr@5"], 0.8)


if __name__ == "__main__":
    unittest.main()
