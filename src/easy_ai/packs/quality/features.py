"""特征层：字符哈希 / tokenizer token / AST 结构 / 混合。

不依赖具体 tokenizer：只要传入带 encode() 的对象即可。
"""
from __future__ import annotations

import re
import zlib
from typing import Iterable, List, Sequence

import numpy as np

DIM = 256


def _hash(token: str, dim: int) -> int:
    return zlib.crc32(token.encode("utf-8")) % dim


def char_features(text: str, dim: int = DIM) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    for size, weight in ((1, 1.0), (2, 0.7), (3, 0.4)):
        for start in range(max(0, len(text) - size + 1)):
            vector[_hash(text[start:start + size], dim)] += weight
    return vector


def token_features(text: str, tokenizer, dim: int = DIM) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    if tokenizer is None:
        return vector
    ids = tokenizer.encode(text)
    for index, token_id in enumerate(ids):
        vector[_hash(f"t{token_id}", dim)] += 1.0
        if index:
            vector[_hash(f"b{ids[index - 1]}_{token_id}", dim)] += 0.5
    return vector


AST_PATTERNS = {
    "dialogue": re.compile(r"^[“「『\"]"),
    "quote": re.compile(r"[“”「」『』\"]"),
    "heading": re.compile(r"^#{1,6}\s"),
    "card": re.compile(r"WB-[A-Z]+-\d{4}"),
    "punct": re.compile(r"[，。！？；：、]"),
}


def ast_features(text: str) -> np.ndarray:
    lines = [line for line in text.splitlines() if line.strip()]
    chars = len(text) or 1
    sentences = [s for s in re.split(r"[。！？]", text) if s.strip()]
    values = [
        len(lines) / 10.0,
        len(sentences) / 10.0,
        (sum(len(s) for s in sentences) / len(sentences) / 50.0) if sentences else 0.0,
        sum(1 for line in lines if AST_PATTERNS["dialogue"].search(line)) / max(1, len(lines)),
        len(AST_PATTERNS["quote"].findall(text)) / chars * 10,
        sum(1 for line in lines if AST_PATTERNS["heading"].search(line)) / max(1, len(lines)),
        len(AST_PATTERNS["card"].findall(text)) / max(1, len(lines)),
        len(AST_PATTERNS["punct"].findall(text)) / chars * 10,
        len(set(text)) / chars,
        text.count("，") / chars * 10,
    ]
    return np.asarray(values, dtype=np.float64)


def combine(texts: Sequence[str], mode: str = "hybrid", tokenizer=None, dim: int = DIM) -> np.ndarray:
    rows: List[np.ndarray] = []
    for text in texts:
        parts = []
        if mode in ("char", "hybrid"):
            parts.append(char_features(text, dim))
        if mode in ("token", "hybrid"):
            parts.append(token_features(text, tokenizer, dim))
        vector = np.sum(parts, axis=0) if parts else np.zeros(dim)
        norm = np.linalg.norm(vector)
        if norm:
            vector = vector / norm
        if mode in ("ast", "hybrid"):
            ast = ast_features(text)
            ast = ast / (np.linalg.norm(ast) or 1.0)
            vector = np.concatenate([vector, ast])
        rows.append(vector)
    return np.asarray(rows, dtype=np.float64)
