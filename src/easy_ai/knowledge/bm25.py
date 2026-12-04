"""纯 Python BM25：倒排索引 + 增量删除。"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence

from .text import tokens as tokenize
from .types import Chunk, Hit


class BM25Index:
    name = "bm25"

    def __init__(self, config: dict | None = None, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.config = dict(config or {})
        self.k1 = float(self.config.get("k1", k1))
        self.b = float(self.config.get("b", b))
        self.chunks: Dict[str, Chunk] = {}
        self.postings: Dict[str, Dict[str, int]] = defaultdict(dict)
        self.lengths: Dict[str, int] = {}
        self.terms: Dict[str, List[str]] = {}
        self._avgdl = 0.0

    def add(self, chunks: Sequence[Chunk]) -> int:
        added = 0
        for chunk in chunks:
            if chunk.chunk_id in self.chunks:
                self.remove([chunk.chunk_id])
            counts = Counter(tokenize(chunk.text))
            self.chunks[chunk.chunk_id] = chunk
            self.lengths[chunk.chunk_id] = sum(counts.values()) or 1
            self.terms[chunk.chunk_id] = list(counts)
            for token, count in counts.items():
                self.postings[token][chunk.chunk_id] = count
            added += 1
        self._recompute()
        return added

    def remove(self, chunk_ids: Sequence[str]) -> int:
        removed = 0
        for chunk_id in chunk_ids:
            if chunk_id not in self.chunks:
                continue
            for token in self.terms.pop(chunk_id, []):
                postings = self.postings.get(token)
                if postings:
                    postings.pop(chunk_id, None)
                    if not postings:
                        self.postings.pop(token, None)
            self.lengths.pop(chunk_id, None)
            self.chunks.pop(chunk_id, None)
            removed += 1
        if removed:
            self._recompute()
        return removed

    def remove_doc(self, doc_id: str) -> int:
        ids = [chunk_id for chunk_id, chunk in self.chunks.items() if chunk.doc_id == doc_id]
        return self.remove(ids)

    def search(self, query: str, *, top_k: int = 8) -> List[Hit]:
        query_tokens = list(dict.fromkeys(tokenize(query)))
        if not query_tokens or not self.chunks:
            return []
        total = len(self.chunks)
        avgdl = self._avgdl or 1.0
        scores: Dict[str, float] = defaultdict(float)
        for token in query_tokens:
            postings = self.postings.get(token)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            for chunk_id, freq in postings.items():
                dl = self.lengths.get(chunk_id, 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * dl / avgdl)
                scores[chunk_id] += idf * freq * (self.k1 + 1) / denominator
        ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
        results = []
        for chunk_id, score in ordered:
            chunk = self.chunks[chunk_id]
            results.append(
                Hit(
                    text=chunk.text,
                    score=float(score),
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    metadata={**chunk.metadata, "raw_text": chunk.raw_text, "index": chunk.index},
                )
            )
        return results

    def clear(self) -> int:
        count = len(self.chunks)
        self.chunks.clear()
        self.postings.clear()
        self.lengths.clear()
        self.terms.clear()
        self._avgdl = 0.0
        return count

    def _recompute(self) -> None:
        self._avgdl = (sum(self.lengths.values()) / len(self.lengths)) if self.lengths else 0.0

    def stats(self) -> dict:
        return {
            "backend": self.name,
            "count": len(self.chunks),
            "docs": len({chunk.doc_id for chunk in self.chunks.values()}),
            "terms": len(self.postings),
            "avgdl": round(self._avgdl, 2),
        }
