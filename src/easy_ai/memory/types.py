"""记忆层公共类型。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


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

    def is_current(self, at: Optional[str] = None) -> bool:
        if self.valid_to is None:
            return True
        return bool(at and at < self.valid_to)
