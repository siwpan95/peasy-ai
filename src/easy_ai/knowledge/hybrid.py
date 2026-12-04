"""混合检索：RRF 融合 BM25 与向量结果。"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .types import Hit


def rrf(result_lists: Sequence[Sequence[Hit]], *, k: int = 60) -> List[Hit]:
    scores = {}
    best = {}
    for results in result_lists:
        for rank, hit in enumerate(results):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank + 1)
            best.setdefault(hit.chunk_id, hit)
    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [
        Hit(
            text=best[chunk_id].text,
            score=float(score),
            doc_id=best[chunk_id].doc_id,
            chunk_id=chunk_id,
            metadata=best[chunk_id].metadata,
        )
        for chunk_id, score in ordered
    ]


class HybridRetriever:
    def __init__(self, bm25, vector=None, reranker=None) -> None:
        self.bm25 = bm25
        self.vector = vector
        self.reranker = reranker

    def search(self, query: str, *, top_k: int = 8, mode: str = "hybrid") -> List[Hit]:
        lists: List[List[Hit]] = []
        if mode in ("bm25", "hybrid"):
            lists.append(self.bm25.search(query, top_k=max(top_k * 2, top_k)))
        if mode in ("vector", "hybrid") and self.vector is not None:
            if self.vector.stats().get("count", 0):
                lists.append(self.vector.search(query, top_k=max(top_k * 2, top_k)))
        lists = [items for items in lists if items]
        if not lists:
            return []
        results = lists[0] if len(lists) == 1 else rrf(lists)
        if self.reranker is not None:
            results = self.reranker.rerank(query, results)
        return results[:top_k]

    def stats(self) -> dict:
        data = {"bm25": self.bm25.stats()}
        if self.vector is not None:
            data["vector"] = self.vector.stats()
        return data
