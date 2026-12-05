"""tokenizer spec：跨仓只传「描述」，不传 Python 对象。

为什么要这样：ai-dacao 之前把 `paixu.textgen.tokenizer` 的实例直接传给
`NeuralIntentClassifier(tokenizer=...)`，于是 peasy 的构造函数就被绑死在别人的
对象上。改成 spec 后，两边各自按同一份描述加载，序列化边界干净。

`kind` 取值：
- ``char``：按 Unicode 码位切分（零依赖，默认；行为完全确定）；
- ``file``：逐行词表，行号即 id（配合 ``path`` 与 ``sha256``）；
- ``hf``：HuggingFace ``tokenizer.json``（GPT-2 字节 BPE + merges），零三方依赖；
- ``custom``：需要插件提供 ``encode``，未安装时明确报错，不假装可用。

``hf`` 与 ai-dacao 的 ``paixu.textgen.tokenizer`` 的 hf 分支**同算法**：
同一份词表 + 同一段文本 → 同一串 id，由 ai-dacao 的
``tools/tokenizer_parity.py`` 做跨仓一致性验证（不是靠肉眼比对）。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from .contract import TOKENIZER_SCHEMA, TokenizerError

KINDS = ("char", "file", "hf", "custom")


def sha256_file(path: str | Path, *, limit: int = 0) -> str:
    digest = hashlib.sha256()
    remaining = int(limit or 0)
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(65536 if not remaining else min(65536, remaining))
            if not chunk:
                break
            digest.update(chunk)
            if remaining:
                remaining -= len(chunk)
                if remaining <= 0:
                    break
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


@dataclass
class TokenizerSpec:
    kind: str = "char"
    name: str = ""
    path: str = ""
    sha256: str = ""
    schema: str = TOKENIZER_SCHEMA
    vocab_size: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"schema": self.schema, "kind": self.kind}
        if self.name:
            payload["name"] = self.name
        if self.path:
            payload["path"] = self.path
        if self.sha256:
            payload["sha256"] = self.sha256
        if self.vocab_size is not None:
            payload["vocab_size"] = int(self.vocab_size)
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TokenizerSpec":
        if not isinstance(data, Mapping):
            raise TokenizerError("tokenizer spec 必须是对象")
        known = {"schema", "kind", "name", "path", "sha256", "vocab_size"}
        raw_size = data.get("vocab_size")
        vocab_size: Optional[int]
        if raw_size is None or raw_size == "":
            vocab_size = None
        else:
            try:
                vocab_size = int(raw_size)
            except (TypeError, ValueError) as exc:
                raise TokenizerError("vocab_size 必须是正整数或省略") from exc
            if vocab_size <= 0:
                raise TokenizerError("vocab_size 必须是正整数或省略")
        spec = cls(
            kind=str(data.get("kind") or "char"),
            name=str(data.get("name") or ""),
            path=str(data.get("path") or ""),
            sha256=str(data.get("sha256") or ""),
            schema=str(data.get("schema") or TOKENIZER_SCHEMA),
            vocab_size=vocab_size,
            extra={key: value for key, value in data.items() if key not in known},
        )
        spec.validate()
        return spec

    def assert_compatible(self, other: "TokenizerSpec") -> None:
        """加载模型前的词表版本断言：两边都给了 vocab_size 时必须相等。

        char 口径无法预知词表大小（Unicode 码位随语料变化），故 None 视为
        「未声明、不校验」，不误报；file/hf/custom 若声明则强校验。
        """
        if self.vocab_size is None or other.vocab_size is None:
            return
        if int(self.vocab_size) != int(other.vocab_size):
            raise TokenizerError(
                f"词表版本不匹配：当前 {self.vocab_size}，模型要求 {other.vocab_size}；"
                "词表一改旧权重必须作废"
            )

    def validate(self) -> List[str]:
        errors: List[str] = []
        if self.kind not in KINDS:
            errors.append(f"kind 必须是 {KINDS} 之一，当前 {self.kind}")
        if self.kind in ("file", "hf", "custom") and not (self.path or self.name):
            errors.append(f"kind={self.kind} 需要 path 或 name")
        if self.kind == "file" and not self.path:
            errors.append("kind=file 需要 path")
        if self.schema != TOKENIZER_SCHEMA:
            errors.append(f"schema 必须是 {TOKENIZER_SCHEMA}")
        if errors:
            raise TokenizerError("；".join(errors))
        return errors


class CharTokenizer:
    """码位切分：同一字符串在任何进程得到同一串整数，便于跨语言复核。"""

    kind = "char"

    def encode(self, text: str) -> List[int]:
        return [ord(char) for char in str(text)]

    __call__ = encode


class FileTokenizer:
    """词表文件：每行一个 token，行号即 id；未登录词统一映射到 0。"""

    kind = "file"

    def __init__(self, vocab: Dict[str, int]) -> None:
        self.vocab = vocab

    @classmethod
    def load(cls, path: str | Path) -> "FileTokenizer":
        target = Path(path).expanduser()
        if not target.is_file():
            raise TokenizerError(f"词表文件不存在：{target}")
        vocab: Dict[str, int] = {}
        for index, line in enumerate(target.read_text(encoding="utf-8").splitlines()):
            token = line.strip()
            if token:
                vocab.setdefault(token, index + 1)
        if not vocab:
            raise TokenizerError(f"词表为空：{target}")
        return cls(vocab)

    def encode(self, text: str) -> List[int]:
        return [self.vocab.get(char, 0) for char in str(text)]

    __call__ = encode


def _bytes_to_unicode() -> Dict[int, str]:
    """GPT-2 的字节→可见字符映射：把 256 个字节压成不含空白/控制符的字符集。"""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(code) for code in cs)))


class HFTokenizer:
    """HuggingFace ``tokenizer.json`` 的 GPT-2 字节 BPE（vocab + merges）。

    为什么不用 ``tokenizers`` 库：切词只需要 ``model.vocab`` 与 ``model.merges``
    两张表，纯 Python 足够；为一个切词引带 Rust 扩展的依赖不值得。

    ``merges`` 决定合并顺序，是这份实现与「GGUF 头部导出」的关键差别 ——
    后者没有 merges，只能拿 ``-len(token)`` 当优先级，BPE 会退化成字符级
    （实测英文 0.93 token/字 vs 真值 0.27）。
    """

    kind = "hf"

    def __init__(self, tokens: List[str], ranks: List[int], vocab: Dict[str, int]) -> None:
        self.tokens = tokens
        self.specials: set = set()
        self.vocab = vocab
        self.rank = {token: ranks[index] for index, token in enumerate(tokens)}
        self.b2u = _bytes_to_unicode()

    @classmethod
    def load(cls, path: str | Path) -> "HFTokenizer":
        target = Path(path).expanduser()
        if not target.is_file():
            raise TokenizerError(f"词表文件不存在：{target}")
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TokenizerError(f"词表不是合法 JSON：{target}", details={"error": str(exc)}) from exc

        model = raw.get("model") if isinstance(raw, dict) else None
        vocab = (model or {}).get("vocab")
        if not isinstance(vocab, dict) or not vocab:
            raise TokenizerError(
                "不是 HuggingFace tokenizer.json：缺 model.vocab",
                details={"path": str(target)},
            )
        merges = (model or {}).get("merges") or []

        # added_tokens（如 <|endoftext|> = 151643）不在 model.vocab 里，
        # 但 decode 需要它：只按 vocab 建表的话，采样到 eos 再还原会 IndexError
        # （实测在训练 10 分钟后的收尾采样步骤崩掉，血本无归）。
        added = raw.get("added_tokens") or []
        size = max([max(vocab.values())] + [int(a.get("id", -1)) for a in added]) + 1
        tokens = [""] * size
        for token, index in vocab.items():
            if 0 <= index < size:
                tokens[index] = token
        specials = []
        for item in added:
            index = int(item.get("id", -1))
            if 0 <= index < size:
                tokens[index] = str(item.get("content") or "")
                if tokens[index].startswith("<|"):
                    specials.append(index)
        # rank 的语义：越小越先合并。有 merges 就用它的下标；
        # 缺失的 token 排在最后（1 << 60 在编码时代表「永不合并」）。
        ranks = [-len(token) for token in tokens]
        for order, pair in enumerate(merges):
            key = "".join(pair.split(" ")) if isinstance(pair, str) else "".join(pair)
            index = vocab.get(key)
            if index is not None:
                ranks[index] = order
        instance = cls(tokens, ranks, vocab)
        instance.specials = set(specials)
        return instance

    @lru_cache(maxsize=50000)
    def _encode_piece(self, piece: str) -> tuple:
        word = "".join(self.b2u[byte] for byte in piece.encode("utf-8"))
        parts = list(word)
        while len(parts) > 1:
            best = None
            best_rank = 1 << 60
            for index in range(len(parts) - 1):
                rank = self.rank.get(parts[index] + parts[index + 1], 1 << 60)
                if rank < best_rank:
                    best_rank, best = rank, (parts[index], parts[index + 1])
            if best is None:
                break
            merged = best[0] + best[1]
            if merged not in self.vocab:
                break
            result = []
            cursor = 0
            while cursor < len(parts):
                if cursor < len(parts) - 1 and (parts[cursor], parts[cursor + 1]) == best:
                    result.append(merged)
                    cursor += 2
                else:
                    result.append(parts[cursor])
                    cursor += 1
            parts = result
        return tuple(self.vocab[part] for part in parts if part in self.vocab)

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        # 切分规则必须与 ai-dacao 的 paixu 实现逐字符相同，否则同一文本两边编码不同，
        # 跨仓一致性测试会失败。不要在这里加捕获组（findall 会返回 tuple）。
        for piece in re.findall(r" ?[A-Za-z]+| ?\d+|[\u4e00-\u9fff]|[^\s]", str(text)):
            ids.extend(self._encode_piece(piece))
        return ids

    __call__ = encode

    def decode(self, ids) -> str:
        lookup = {value: key for key, value in self.b2u.items()}
        # 特殊 token（<|endoftext|> 之类）不是字节序列，拼接时跳过，否则 bytes 解码会丢内容
        joined = "".join(
            self.tokens[i] for i in ids
            if 0 <= i < len(self.tokens) and i not in self.specials
            and self.tokens[i] and all(c in lookup for c in self.tokens[i]))

        raw = [lookup[char] for char in joined if char in lookup]
        return bytes(raw).decode("utf-8", "ignore")


def load_tokenizer(spec: TokenizerSpec | Mapping[str, Any] | None, *, verify: bool = True) -> Callable[[str], List[int]]:
    """按 spec 加载；`hf` / `custom` 未安装插件时抛 ``TokenizerError``。"""
    if spec is None:
        return CharTokenizer()
    if isinstance(spec, Mapping):
        spec = TokenizerSpec.from_dict(spec)
    if not isinstance(spec, TokenizerSpec):
        raise TokenizerError("tokenizer spec 类型不正确")
    spec.validate()

    if spec.kind == "char":
        return CharTokenizer()

    def verified() -> None:
        if verify and spec.sha256:
            actual = sha256_file(spec.path)
            if actual != spec.sha256:
                raise TokenizerError(
                    f"词表哈希不匹配：期望 {spec.sha256[:12]}… 实际 {actual[:12]}…",
                    details={"path": spec.path},
                )

    if spec.kind == "file":
        verified()
        return FileTokenizer.load(spec.path)

    if spec.kind == "hf":
        verified()
        return HFTokenizer.load(spec.path)

    raise TokenizerError(
        f"tokenizer kind={spec.kind} 需要插件提供 encode(text)->list[int]；"
        "当前未实现，请改用 kind=char/file/hf",
        details={"kind": spec.kind, "name": spec.name},
    )


__all__ = [
    "CharTokenizer",
    "FileTokenizer",
    "HFTokenizer",
    "KINDS",
    "TokenizerSpec",
    "load_tokenizer",
    "sha256_file",
    "sha256_text",
]
