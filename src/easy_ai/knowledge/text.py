"""中英混合分词：CJK 单字 + 二元组，拉丁词；零依赖。"""
from __future__ import annotations

import re
import unicodedata
from typing import List

_CJK_RUN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+")
_LATIN = re.compile(r"[a-z0-9_]+")
_STOP = {
    "的", "了", "是", "在", "和", "与", "及", "或", "我", "你", "他", "她", "它",
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are",
}


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").lower()


def tokens(text: str) -> List[str]:
    text = normalize(text)
    result: List[str] = []
    for run in _CJK_RUN.findall(text):
        result.extend(ch for ch in run if ch not in _STOP)
        result.extend(run[i:i + 2] for i in range(len(run) - 1))
    result.extend(word for word in _LATIN.findall(text) if word not in _STOP and len(word) > 1)
    return result


def fts_query(text: str) -> str:
    """把查询转成 FTS5 的 OR 表达式；每个 token 加引号避免语法字符。"""
    unique = []
    for token in tokens(text):
        if token not in unique:
            unique.append(token)
        if len(unique) >= 32:
            break
    return " OR ".join(f'"{token}"' for token in unique)


def fts_document(text: str) -> str:
    """索引侧 token 串：空格分隔，供 FTS5 unicode61 当词处理。"""
    return " ".join(tokens(text))
