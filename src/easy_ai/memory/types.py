"""记忆层公共类型：一条可序列化、带时间与来源的记忆。"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class MemoryItem:
    id: str = ""
    kind: str = "episodic"  # episodic / semantic / procedural / profile
    text: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    scope: str = "default"
    subject: Optional[str] = None
    predicate: Optional[str] = None
    object: Optional[str] = None
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None
    confidence: float = 1.0
    source: str = ""
    created_at: str = ""
    embedding: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.id:
            self.id = uuid.uuid4().hex[:12]
        if not self.created_at:
            self.created_at = utc_now()
        if self.kind == "semantic" and not self.valid_from:
            self.valid_from = self.created_at

    def is_current(self, at: Optional[str] = None) -> bool:
        if self.valid_to is None:
            return True
        if at is None:
            return False
        start = self.valid_from or ""
        return bool(start <= at < self.valid_to)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryItem":
        known = {field_name for field_name in cls.__dataclass_fields__}
        payload = {key: value for key, value in data.items() if key in known}
        return cls(**payload)
