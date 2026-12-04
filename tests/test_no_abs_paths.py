"""去盘符扫描：源码与 schema 不出现本地绝对路径（治理铁律 5）。"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = (
    re.compile(r"[A-Za-z]:\\\\"),
    re.compile(r"/g/repos", re.IGNORECASE),
    re.compile(r"/Users/"),
    re.compile(r"/home/"),
)


class TestNoAbsolutePaths(unittest.TestCase):
    def test_sources_have_no_drive_paths(self):
        offenders = []
        for folder in ("src", "schema"):
            for path in (ROOT / folder).rglob("*"):
                if not path.is_file() or path.suffix not in {".py", ".json", ".md"}:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                for pattern in PATTERNS:
                    if pattern.search(text):
                        offenders.append(f"{path.relative_to(ROOT)}: {pattern.pattern}")
        self.assertEqual(offenders, [], f"发现绝对路径：{offenders}")


if __name__ == "__main__":
    unittest.main()
