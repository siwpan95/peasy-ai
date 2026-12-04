"""工作记忆：分区、token 预算、压缩。"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

from ..models.usage import estimate_tokens

SECTIONS = ("system", "task", "recent", "retrieved", "tool", "scratch")


class WorkingMemory:
    """一次请求内的上下文分区；不持久化。"""

    def __init__(self, max_tokens: int = 4096) -> None:
        self.max_tokens = int(max_tokens)
        self._sections: "OrderedDict[str, List[Tuple[str, bool]]]" = OrderedDict(
            (name, []) for name in SECTIONS
        )

    def add(self, section: str, text: str, *, pin: bool = False) -> None:
        if section not in self._sections:
            raise KeyError(f"未知分区：{section}；可用：{', '.join(SECTIONS)}")
        if text:
            self._sections[section].append((text, pin))

    def pin(self, section: str, text: str) -> None:
        self.add(section, text, pin=True)

    def render(self) -> str:
        lines = []
        for name, entries in self._sections.items():
            if not entries:
                continue
            lines.append(f"## {name}")
            lines.extend(text for text, _ in entries)
        return "\n".join(lines)

    def usage(self) -> int:
        return estimate_tokens(self.render())

    def compact(self) -> int:
        """丢弃未钉住的最旧条目，直到回到预算内；返回丢弃条数。"""
        removed = 0
        while self.usage() > self.max_tokens:
            dropped = False
            for entries in self._sections.values():
                if len(entries) > 1 and not entries[0][1]:
                    entries.pop(0)
                    removed += 1
                    dropped = True
                    break
            if not dropped:
                # 只剩钉住条目或单条超长：截断最长的一条
                longest = None
                for entries in self._sections.values():
                    for index, (text, pinned) in enumerate(entries):
                        if not pinned and (longest is None or len(text) > len(longest[2])):
                            longest = (entries, index, text)
                if longest is None:
                    break
                entries, index, text = longest
                entries[index] = (text[: max(1, len(text) // 2)], False)
                removed += 1
        return removed

    def clear(self, section: str | None = None) -> None:
        if section:
            self._sections[section].clear()
        else:
            for entries in self._sections.values():
                entries.clear()

    def snapshot(self) -> Dict[str, List[str]]:
        return {name: [text for text, _ in entries] for name, entries in self._sections.items()}
