"""确定性质量信号：只做硬 reject，不做“好文判定”。"""
from __future__ import annotations

import re
from collections import Counter

TRANSITIONS = ("然而", "但是", "不过", "因此", "所以", "于是", "接着", "然后")
PUNCT = re.compile(r"[，。！？；：、]")


def rule_signal(text: str) -> dict:
    text = text.strip()
    length = len(text)
    sentences = [s for s in re.split(r"[。！？]", text) if s.strip()]
    lengths = [len(s) for s in sentences] or [length]
    mean = sum(lengths) / len(lengths)
    variance = sum((value - mean) ** 2 for value in lengths) / len(lengths)
    grams = Counter(text[index:index + 4] for index in range(max(0, length - 3)))
    repeat = max(grams.values(), default=0) / max(1, length - 3)
    punct = len(PUNCT.findall(text)) / max(1, length)
    transition = sum(text.count(word) for word in TRANSITIONS) / max(1, len(sentences))
    reasons = []
    if length < 12:
        reasons.append("too_short")
    if repeat > 0.25:
        reasons.append("repeated_ngram")
    if punct < 0.02:
        reasons.append("no_punctuation")
    if variance < 1.0 and len(sentences) >= 3:
        reasons.append("flat_sentences")
    return {"reject": bool(reasons), "reasons": reasons,
            "length": length, "repeat": round(repeat, 3), "punct": round(punct, 3),
            "transition": round(transition, 3), "variance": round(variance, 1)}
