"""索引清单：版本、来源哈希、文档哈希、chunk 统计。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass
class IndexManifest:
    schema: str = "peasy.index.manifest/v1"
    created_at: str = ""
    backend: str = ""
    chunk_count: int = 0
    doc_count: int = 0
    docs: Dict[str, str] = field(default_factory=dict)
    source_hash: str = ""
    embedding: str = "hashing"
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "created_at": self.created_at,
            "backend": self.backend,
            "chunk_count": self.chunk_count,
            "doc_count": self.doc_count,
            "docs": dict(self.docs),
            "source_hash": self.source_hash,
            "embedding": self.embedding,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IndexManifest":
        known = {name for name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in known})

    @classmethod
    def load(cls, path: str | Path) -> "IndexManifest":
        target = Path(path)
        if not target.is_file():
            return cls()
        try:
            return cls.from_dict(json.loads(target.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return cls()

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        temp.replace(target)
