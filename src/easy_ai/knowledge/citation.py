"""引用：把命中转成可追溯的编号片段。"""
from __future__ import annotations

import re
from typing import List, Sequence

from .types import Hit

_MARKER = re.compile(r"\[(\d+)\]")


def format_citations(hits: Sequence[Hit]) -> List[dict]:
    citations = []
    for index, hit in enumerate(hits, 1):
        citations.append(
            {
                "n": index,
                "doc_id": hit.doc_id,
                "chunk_id": hit.chunk_id,
                "score": round(hit.score, 6),
                **hit.metadata,
            }
        )
    return citations


def render_context(hits: Sequence[Hit], *, max_chars: int = 4000) -> str:
    parts = []
    used = 0
    for index, hit in enumerate(hits, 1):
        text = hit.metadata.get("raw_text") or hit.text
        block = f"[{index}] {text.strip()}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def citation_coverage(answer: str, hits: Sequence[Hit]) -> float:
    """答案里出现的 [n] 覆盖了多少条命中；无命中时返回 0。"""
    if not hits:
        return 0.0
    used = {int(match) for match in _MARKER.findall(answer or "")}
    valid = {index for index in used if 1 <= index <= len(hits)}
    return round(len(valid) / len(hits), 4)
