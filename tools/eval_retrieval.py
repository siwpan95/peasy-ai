#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检索金标：Recall@k / MRR@k / Top-1 引用正确率。

用法：
    python tools/eval_retrieval.py --docs eval/kb --gold eval/knowledge_gold.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from easy_ai.kernel import Config
from easy_ai.knowledge import IndexManager


def evaluate(docs: str, gold: str, top_k: int = 5) -> dict:
    rows = [
        json.loads(line)
        for line in Path(gold).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with tempfile.TemporaryDirectory() as tmp:
        config = Config.load(overrides={
            "knowledge": {
                "index": {"backend": "sqlite", "path": str(Path(tmp) / "eval.sqlite3")},
                "chunk": {"strategy": "heading", "size": 400, "overlap": 40},
                "retrieval": {"mode": "bm25", "top_k": top_k},
            }
        })
        manager = IndexManager(config)
        try:
            manager.build([docs], force=True)
            recall = mrr = top1 = 0.0
            misses = []
            for row in rows:
                expected = row["expected"]
                hits = manager.search(row["query"], top_k=top_k)
                ranks = [
                    index for index, hit in enumerate(hits)
                    if str(hit.metadata.get("source", "")).endswith(expected)
                ]
                if ranks:
                    recall += 1.0
                    mrr += 1.0 / (ranks[0] + 1)
                    if ranks[0] == 0:
                        top1 += 1.0
                else:
                    misses.append({"query": row["query"], "expected": expected,
                                   "got": [hit.metadata.get("source") for hit in hits]})
        finally:
            manager.close()
    total = max(1, len(rows))
    return {
        "queries": len(rows),
        f"recall@{top_k}": round(recall / total, 4),
        f"mrr@{top_k}": round(mrr / total, 4),
        "top1_accuracy": round(top1 / total, 4),
        "misses": misses,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="检索金标")
    parser.add_argument("--docs", default=str(ROOT / "eval" / "kb"))
    parser.add_argument("--gold", default=str(ROOT / "eval" / "knowledge_gold.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    result = evaluate(args.docs, args.gold, args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result[f"recall@{args.top_k}"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
