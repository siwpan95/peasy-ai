"""重排：词法重叠（默认）；可替换为 provider rerank。"""
from __future__ import annotations

from typing import List, Sequence

from .text import tokens as tokenize
from .types import Hit


class LexicalReranker:
    name = "lexical"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})

    def rerank(self, query: str, hits: Sequence[Hit]) -> List[Hit]:
        query_terms = set(tokenize(query))
        if not query_terms:
            return list(hits)
        rescored = []
        for hit in hits:
            doc_terms = set(tokenize(hit.text))
            overlap = len(query_terms & doc_terms) / len(query_terms)
            rescored.append(
                Hit(
                    text=hit.text,
                    score=round(0.8 * overlap + 0.2 * min(1.0, hit.score), 6),
                    doc_id=hit.doc_id,
                    chunk_id=hit.chunk_id,
                    metadata=hit.metadata,
                )
            )
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored


class ProviderReranker:
    name = "provider"

    def __init__(self, provider, config: dict | None = None) -> None:
        self.provider = provider
        self.config = dict(config or {})

    def rerank(self, query: str, hits: Sequence[Hit]) -> List[Hit]:
        if not hits:
            return []
        scores = self.provider.rerank(query, [hit.text for hit in hits])
        rescored = [
            Hit(text=hit.text, score=float(score), doc_id=hit.doc_id,
                chunk_id=hit.chunk_id, metadata=hit.metadata)
            for hit, score in zip(hits, scores)
        ]
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored
