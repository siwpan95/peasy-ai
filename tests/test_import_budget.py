"""导入预算：包根只加载版本常量，不拖入 AI 栈。"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGET_MS = 80.0

CODE = r"""
import sys, time
sys.path.insert(0, 'src')
start = time.perf_counter()
import easy_ai
elapsed = (time.perf_counter() - start) * 1000
loaded = 'easy_ai.ai.core' in sys.modules
print(f"{elapsed:.2f} {int(loaded)}")
"""


class TestImportBudget(unittest.TestCase):
    def test_import_is_lazy_and_fast(self):
        result = subprocess.run(
            [sys.executable, "-c", CODE],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        elapsed_text, loaded_text = result.stdout.strip().split()
        elapsed = float(elapsed_text)
        self.assertLess(elapsed, BUDGET_MS, f"import easy_ai 耗时 {elapsed:.1f}ms，超出预算 {BUDGET_MS}ms")
        self.assertEqual(loaded_text, "0", "包根不应在 import 时加载 easy_ai.ai.core")


if __name__ == "__main__":
    unittest.main()
