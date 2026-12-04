"""文档源：目录/文件读取、标题推断、内容哈希。"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, List, Sequence, Union

from .types import Document

TEXT_SUFFIXES = {
    ".md", ".markdown", ".txt", ".rst", ".csv", ".json", ".jsonl",
    ".py", ".yaml", ".yml", ".toml", ".ini", ".log", ".html", ".htm",
}
_SKIP_DIRS = {".git", ".peasy", "__pycache__", "node_modules", "build", "dist"}


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def doc_id_for(source: str) -> str:
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


def _title_for(text: str, path: Path) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
        if stripped:
            return stripped[:80]
    return path.stem


def _iter_files(paths: Sequence[str]) -> Iterable[Path]:
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            for candidate in sorted(path.rglob("*")):
                if any(part in _SKIP_DIRS for part in candidate.parts):
                    continue
                if candidate.is_file() and candidate.suffix.lower() in TEXT_SUFFIXES:
                    yield candidate
        elif path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
            yield path


def load_documents(
    paths: Union[str, Sequence[str]],
    *,
    max_bytes: int = 2_000_000,
) -> List[Document]:
    if isinstance(paths, str):
        paths = [paths]
    documents: List[Document] = []
    for path in _iter_files(paths):
        try:
            if path.stat().st_size > max_bytes:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not text.strip():
            continue
        source = str(path)
        documents.append(
            Document(
                doc_id=doc_id_for(source),
                source=source,
                text=text,
                title=_title_for(text, path),
                content_hash=content_hash(text),
                metadata={"path": source, "suffix": path.suffix.lower()},
            )
        )
    return documents
