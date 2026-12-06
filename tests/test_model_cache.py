"""本地模型缓存探测：双来源扫描、完整度、repo 解析、类型推断（纯临时目录，零三方依赖）。"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.models.cache import (  # noqa: E402
    discover,
    inspect_snapshot,
    resolve_cached_model,
    scan_source,
)


def _fake_hf(root: Path, repo_dir: str = "models--acme--TinyLM", rev: str = "abc123") -> Path:
    snap = root / repo_dir / "snapshots" / rev
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
    (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"x" * 128)
    return snap


def _fake_ms(root: Path, incomplete: bool = False) -> Path:
    snap = root / "org--DocKit" / "snapshots" / "master"
    snap.mkdir(parents=True)
    (snap / "models" / "Layout").mkdir(parents=True)
    (snap / "models" / "Layout" / "inference.pdiparams").write_bytes(b"y" * 64)
    if incomplete:
        (snap / "models" / "Layout" / "inference.pdiparams.incomplete").write_bytes(b"z")
    return snap


class TestDiscovery(unittest.TestCase):
    def test_hf_repo_decoding_and_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_hf(root)
            rows = scan_source("hf", root)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row.repo, "acme/TinyLM")
            self.assertEqual(row.kind, "causal_lm")
            self.assertTrue(row.ready)
            snap = root / "models--acme--TinyLM" / "snapshots" / "abc123"
            expected = sum(p.stat().st_size for p in snap.iterdir() if p.is_file())
            self.assertEqual(row.size_bytes, expected)

    def test_modelscope_incomplete_marks_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_ms(root, incomplete=True)
            rows = scan_source("modelscope", root)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row.repo, "org/DocKit")
            self.assertEqual(row.kind, "pdf_bundle")
            self.assertFalse(row.ready)
            self.assertEqual(len(row.incomplete), 1)
            self.assertTrue(any(".incomplete" in note for note in row.notes))

    def test_empty_root_is_empty_not_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(scan_source("hf", Path(tmp)), [])
            self.assertEqual(scan_source("modelscope", Path(tmp) / "nope"), [])

    def test_unknown_source_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                scan_source("unknown", Path(tmp))

    def test_discover_accepts_explicit_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            hf, ms = base / "hf", base / "ms"
            _fake_hf(hf)
            _fake_ms(ms)
            rows = discover([("hf", hf), ("modelscope", ms)])
            self.assertEqual([r.repo for r in rows], ["acme/TinyLM", "org/DocKit"])


class TestResolve(unittest.TestCase):
    def test_resolve_ready_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = _fake_hf(root)
            found = resolve_cached_model("ACME/tinylm", roots=[("hf", root)])
            self.assertEqual(found, snap)

    def test_resolve_skips_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_ms(root, incomplete=True)
            self.assertIsNone(resolve_cached_model("org/DocKit", roots=[("modelscope", root)]))

    def test_resolve_kind_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_hf(root)
            self.assertIsNone(resolve_cached_model("acme/TinyLM", kind="audio_sep", roots=[("hf", root)]))


class TestInspectSnapshot(unittest.TestCase):
    def test_missing_dir_is_honest(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = inspect_snapshot("hf", "acme/x", "rev", Path(tmp) / "absent")
            self.assertFalse(row.ready)
            self.assertIn("不存在", row.notes[0])

    def test_json_serializable(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = inspect_snapshot("hf", "acme/x", "rev", _fake_hf(Path(tmp)))
            self.assertIsInstance(json.loads(json.dumps(row.to_dict(), ensure_ascii=False)), dict)


class TestCLI(unittest.TestCase):
    def test_model_cache_json(self):
        repo_root = Path(__file__).resolve().parents[1]
        env = dict(__import__("os").environ)
        with tempfile.TemporaryDirectory() as tmp:
            env["HF_HOME"] = str(Path(tmp) / "hf")
            env["MODELSCOPE_CACHE"] = str(Path(tmp) / "ms")
            out = subprocess.run(
                [sys.executable, "-m", "easy_ai.main", "model", "cache", "--json"],
                cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIsInstance(json.loads(out.stdout), list)


if __name__ == "__main__":
    unittest.main()
