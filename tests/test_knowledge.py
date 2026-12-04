"""知识层：分词、切块、BM25、SQLite FTS、增量索引、引用、CLI。"""

import contextlib
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel import Config
from easy_ai.knowledge import (
    BM25Index,
    Chunk,
    Document,
    HashingEmbedder,
    HybridRetriever,
    IndexManager,
    KnowledgeBase,
    SqliteFTSIndex,
    chunk_document,
    citation_coverage,
    format_citations,
    render_context,
    rrf,
    tokens,
)


class TestTextAndChunk(unittest.TestCase):
    def test_tokens(self):
        result = tokens("苹果香蕉 and apple")
        self.assertIn("苹果", result)
        self.assertIn("果香", result)
        self.assertIn("apple", result)

    def test_heading_chunks_use_heading_not_title(self):
        document = Document(
            doc_id="d1",
            source="a.md",
            title="水果",
            text="# 水果\n\n苹果是水果。\n\n# 汽车\n\n汽车有轮胎。\n",
            content_hash="h1",
        )
        chunks = chunk_document(document, strategy="heading", size=200, overlap=20)
        self.assertEqual(len(chunks), 2)
        self.assertIn("【水果】", chunks[0].text)
        self.assertIn("【汽车】", chunks[1].text)
        self.assertNotIn("水果 > 汽车", chunks[1].text)

    def test_fixed_chunk_overlap(self):
        document = Document(doc_id="d", source="s", text="甲" * 500, content_hash="h")
        chunks = chunk_document(document, strategy="fixed", size=200, overlap=50)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertLessEqual(max(len(chunk.raw_text) for chunk in chunks), 200)


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index()
        self.index.add([
            Chunk("c1", "d1", "苹果和香蕉都是水果"),
            Chunk("c2", "d2", "汽车有轮胎和发动机"),
            Chunk("c3", "d3", "香蕉富含钾"),
        ])

    def test_ranking(self):
        hits = self.index.search("香蕉", top_k=3)
        self.assertEqual(hits[0].chunk_id in {"c1", "c3"}, True)
        self.assertNotIn("c2", [hit.chunk_id for hit in hits[:2]])

    def test_remove_doc(self):
        self.assertEqual(self.index.remove_doc("d1"), 1)
        self.assertEqual(self.index.stats()["count"], 2)
        self.assertEqual(self.index.search("苹果"), [])

    def test_performance(self):
        index = BM25Index()
        index.add([
            Chunk(f"c{i}", f"d{i}", f"这是第{i}条测试文档，包含苹果、香蕉、汽车等词。")
            for i in range(2000)
        ])
        started = time.perf_counter()
        for _ in range(20):
            index.search("苹果 香蕉", top_k=10)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 2.0, f"2000 chunk 20 次检索耗时 {elapsed:.3f}s")


class TestFusionAndCitation(unittest.TestCase):
    def test_rrf(self):
        from easy_ai.knowledge import Hit

        left = [Hit(text="a", chunk_id="a"), Hit(text="b", chunk_id="b")]
        right = [Hit(text="b", chunk_id="b"), Hit(text="c", chunk_id="c")]
        fused = rrf([left, right])
        self.assertEqual(fused[0].chunk_id, "b")
        self.assertEqual(len(fused), 3)

    def test_citations(self):
        from easy_ai.knowledge import Hit

        hits = [
            Hit(text="苹果是水果", chunk_id="c1", doc_id="d1",
                metadata={"source": "a.md", "raw_text": "苹果是水果"}),
            Hit(text="汽车有轮胎", chunk_id="c2", doc_id="d2",
                metadata={"source": "b.md", "raw_text": "汽车有轮胎"}),
        ]
        citations = format_citations(hits)
        self.assertEqual(citations[0]["n"], 1)
        context = render_context(hits)
        self.assertIn("[1] 苹果是水果", context)
        self.assertEqual(citation_coverage("答案 [1][2]", hits), 1.0)
        self.assertEqual(citation_coverage("无引用", hits), 0.0)


class TestSqliteIndex(unittest.TestCase):
    def test_persistence_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "index.sqlite3")
            index = SqliteFTSIndex({"path": path})
            index.add([
                Chunk("c1", "d1", "苹果和香蕉都是水果"),
                Chunk("c2", "d2", "汽车有轮胎和发动机"),
            ])
            index.close()
            reopened = SqliteFTSIndex({"path": path})
            hits = reopened.search("水果", top_k=5)
            self.assertEqual([hit.chunk_id for hit in hits], ["c1"])
            self.assertEqual(reopened.remove_doc("d1"), 1)
            self.assertEqual(reopened.search("水果"), [])
            reopened.close()


class TestIndexManager(unittest.TestCase):
    def _config(self, tmp, backend="sqlite"):
        path = Path(tmp) / "index.sqlite3"
        return Config.load(overrides={
            "knowledge": {
                "index": {"backend": backend, "path": str(path)},
                "chunk": {"strategy": "heading", "size": 200, "overlap": 20},
                "retrieval": {"mode": "bm25", "top_k": 5},
            }
        })

    def test_build_search_and_incremental(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            path = docs / "a.md"
            path.write_text("# 水果\n\n苹果和香蕉都是水果。\n", encoding="utf-8")
            manager = IndexManager(self._config(tmp))
            first = manager.build([str(docs)])
            self.assertEqual(first["added_docs"], 1)
            self.assertGreaterEqual(first["chunks"], 1)
            hits = manager.search("香蕉")
            self.assertEqual(len(hits), 1)
            self.assertIn("香蕉", hits[0].text)

            second = manager.build([str(docs)])
            self.assertEqual(second["skipped_docs"], 1)

            path.write_text("# 水果\n\n苹果和香蕉都是水果。\n\n# 汽车\n\n汽车有轮胎。\n", encoding="utf-8")
            third = manager.build([str(docs)])
            self.assertEqual(third["added_docs"], 1)
            self.assertEqual(len(manager.search("轮胎")), 1)
            self.assertEqual(len(manager.search("香蕉")), 1)
            manager.close()

    def test_memory_backend_rebuilds(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            (docs / "a.md").write_text("# 标题\n\n内容苹果。\n", encoding="utf-8")
            config = self._config(tmp, backend="memory")
            manager = IndexManager(config)
            manager.build([str(docs)])
            self.assertEqual(len(manager.search("苹果")), 1)
            manager.close()


class TestKnowledgeCli(unittest.TestCase):
    def _setup(self, tmp):
        docs = Path(tmp) / "docs"
        docs.mkdir()
        (docs / "a.md").write_text("# 水果\n\n苹果和香蕉都是水果。\n", encoding="utf-8")
        config = Path(tmp) / "c.json"
        config.write_text(json.dumps({
            "knowledge": {
                "index": {"backend": "sqlite", "path": str(Path(tmp) / "index.sqlite3")},
                "chunk": {"size": 200, "overlap": 20},
                "retrieval": {"mode": "bm25", "top_k": 5},
            }
        }), encoding="utf-8")
        return docs, str(config)

    def test_build_search_stats_drop(self):
        from easy_ai.interfaces.cli import dispatch
        from easy_ai.main import build_parser

        with tempfile.TemporaryDirectory() as tmp:
            docs, config_path = self._setup(tmp)
            parser = build_parser()
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(parser.parse_args([
                    "index", "build", "--path", str(docs), "--config", config_path, "--json",
                ]))
            result = json.loads(buffer.getvalue())
            self.assertEqual(result["added_docs"], 1)

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(parser.parse_args([
                    "index", "search", "香蕉", "--config", config_path, "--json",
                ]))
            hits = json.loads(buffer.getvalue())
            self.assertEqual(len(hits), 1)

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(parser.parse_args(["index", "stats", "--config", config_path, "--json"]))
            stats = json.loads(buffer.getvalue())
            self.assertGreaterEqual(stats["count"], 1)

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                dispatch(parser.parse_args(["index", "drop", "--config", config_path, "--yes"]))
            self.assertIn("已清空", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
