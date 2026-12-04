"""切块：标题优先，过长段落再按窗口切；带上下文前缀。"""
from __future__ import annotations

import re
from typing import List, Tuple

from .types import Chunk, Document

_HEADING = re.compile(r"(?m)^(#{1,6})\s+(.+?)\s*$")


def _sections(text: str) -> List[Tuple[str, int, int]]:
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [("", 0, len(text))]
    sections: List[Tuple[str, int, int]] = []
    if matches[0].start() > 0:
        sections.append(("", 0, matches[0].start()))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections.append((match.group(2).strip(), match.end(), end))
    return sections


def _windows(text: str, size: int, overlap: int) -> List[Tuple[int, int]]:
    size = max(1, int(size))
    step = max(1, size - max(0, int(overlap)))
    if len(text) <= size:
        return [(0, len(text))]
    spans = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        spans.append((start, end))
        if end >= len(text):
            break
        start += step
    return spans


def chunk_document(
    document: Document,
    *,
    strategy: str = "heading",
    size: int = 800,
    overlap: int = 80,
) -> List[Chunk]:
    chunks: List[Chunk] = []
    sections = _sections(document.text) if strategy in ("heading", "parent_child") else [("", 0, len(document.text))]
    for heading, section_start, section_end in sections:
        section_text = document.text[section_start:section_end]
        if not section_text.strip():
            continue
        spans = _windows(section_text, size, overlap)
        for local_start, local_end in spans:
            raw = section_text[local_start:local_end].strip()
            if not raw:
                continue
            prefix = heading or document.title
            display = f"【{prefix}】\n{raw}" if prefix else raw
            index = len(chunks)
            chunk_id = f"{document.doc_id}:{document.content_hash[:8]}:{index}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    text=display,
                    raw_text=raw,
                    index=index,
                    start=section_start + local_start,
                    end=section_start + local_end,
                    metadata={
                        "source": document.source,
                        "title": document.title,
                        "heading": heading,
                        "content_hash": document.content_hash,
                    },
                )
            )
    return chunks
