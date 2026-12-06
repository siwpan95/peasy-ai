"""向量检索：确定性哈希嵌入 + 内存余弦索引（可选 numpy 加速）。"""
from __future__ import annotations

import math
import zlib
from typing import Any, Dict, List, Sequence

from .text import tokens as tokenize
from .types import Chunk, Hit


class HashingEmbedder:
    """无模型、确定性；只用于离线演示与测试，不代表语义质量。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = int(dim)

    def _index(self, token: str) -> int:
        return zlib.crc32(token.encode("utf-8")) % self.dim

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.dim
            for token in tokenize(text):
                vector[self._index(token)] += 1.0
                if len(token) == 2:
                    vector[self._index(token)] += 0.5
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


class MemoryVectorIndex:
    name = "vector-memory"

    def __init__(self, config: dict | None = None, embedder: Any = None) -> None:
        self.config = dict(config or {})
        # 外部嵌入通道（duck-type .embed(texts)）：传 provider（如 hf_local mode=embed）
        # 即切换到语义向量；默认仍 HashingEmbedder（离线兜底，零依赖不变）。
        self.embedder: Any = embedder if embedder is not None else HashingEmbedder(
            int(self.config.get("dim", 256) or 256)
        )
        self.chunks: Dict[str, Chunk] = {}
        self.vectors: Dict[str, List[float]] = {}

    def add(self, chunks: Sequence[Chunk]) -> int:
        vectors = self.embedder.embed([chunk.text for chunk in chunks])
        for chunk, vector in zip(chunks, vectors):
            self.chunks[chunk.chunk_id] = chunk
            self.vectors[chunk.chunk_id] = vector
        return len(chunks)

    def remove(self, chunk_ids: Sequence[str]) -> int:
        removed = 0
        for chunk_id in chunk_ids:
            if self.chunks.pop(chunk_id, None) is not None:
                self.vectors.pop(chunk_id, None)
                removed += 1
        return removed

    def remove_doc(self, doc_id: str) -> int:
        return self.remove([cid for cid, chunk in self.chunks.items() if chunk.doc_id == doc_id])

    def search(self, query: str, *, top_k: int = 8) -> List[Hit]:
        if not self.chunks:
            return []
        query_vector = self.embedder.embed([query])[0]
        scored = []
        for chunk_id, vector in self.vectors.items():
            score = sum(a * b for a, b in zip(query_vector, vector))
            scored.append((chunk_id, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        results = []
        for chunk_id, score in scored[:top_k]:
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
        self.vectors.clear()
        return count

    def stats(self) -> dict:
        return {
            "backend": self.name,
            "count": len(self.chunks),
            "docs": len({chunk.doc_id for chunk in self.chunks.values()}),
            "dim": getattr(self.embedder, "dim", 0),
            "embedder": getattr(self.embedder, "name", type(self.embedder).__name__),
        }
