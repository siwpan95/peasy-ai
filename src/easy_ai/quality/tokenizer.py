"""tokenizer spec：跨仓只传「描述」，不传 Python 对象。

为什么要这样：ai-dacao 之前把 `paixu.textgen.tokenizer` 的实例直接传给
`NeuralIntentClassifier(tokenizer=...)`，于是 peasy 的构造函数就被绑死在别人的
对象上。改成 spec 后，两边各自按同一份描述加载，序列化边界干净。

`kind` 取值：
- ``char``：按 Unicode 码位切分（零依赖，默认；行为完全确定）；
- ``file``：逐行词表，行号即 id（配合 ``path`` 与 ``sha256``）；
- ``hf`` / ``custom``：需要插件提供 ``encode``，未安装时明确报错，不假装可用。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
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
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"schema": self.schema, "kind": self.kind}
        if self.name:
            payload["name"] = self.name
        if self.path:
            payload["path"] = self.path
        if self.sha256:
            payload["sha256"] = self.sha256
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TokenizerSpec":
        if not isinstance(data, Mapping):
            raise TokenizerError("tokenizer spec 必须是对象")
        known = {"schema", "kind", "name", "path", "sha256"}
        spec = cls(
            kind=str(data.get("kind") or "char"),
            name=str(data.get("name") or ""),
            path=str(data.get("path") or ""),
            sha256=str(data.get("sha256") or ""),
            schema=str(data.get("schema") or TOKENIZER_SCHEMA),
            extra={key: value for key, value in data.items() if key not in known},
        )
        spec.validate()
        return spec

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

    if spec.kind == "file":
        if verify and spec.sha256:
            actual = sha256_file(spec.path)
            if actual != spec.sha256:
                raise TokenizerError(
                    f"词表哈希不匹配：期望 {spec.sha256[:12]}… 实际 {actual[:12]}…",
                    details={"path": spec.path},
                )
        return FileTokenizer.load(spec.path)

    raise TokenizerError(
        f"tokenizer kind={spec.kind} 需要插件提供 encode(text)->list[int]；"
        "当前未安装，请改用 kind=char/file 或安装对应插件",
        details={"kind": spec.kind, "name": spec.name},
    )


__all__ = [
    "CharTokenizer",
    "FileTokenizer",
    "KINDS",
    "TokenizerSpec",
    "load_tokenizer",
    "sha256_file",
    "sha256_text",
]
