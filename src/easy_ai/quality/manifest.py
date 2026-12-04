"""模型清单：只描述事实，不携带模型对象。

``manifest()`` 是整个契约里最容易被滥用的方法——一旦它返回 pickle 或 tokenizer 实例，
跨进程就又不成立了。所以这里只有：版本号、标签集、数据集哈希、tokenizer spec、
指标与时间戳。模型本身留在 ``current.pkl``，由 peasy 自己加载。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from ..kernel.errors import CheckpointError
from .contract import MANIFEST_SCHEMA, QualityError


@dataclass
class ModelManifest:
    model_version: str = ""
    label_mode: str = "quality"
    labels: List[str] = field(default_factory=list)
    dataset_sha256: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    tokenizer: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    model_sha256: str = ""
    parent: str = ""
    schema: str = MANIFEST_SCHEMA

    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "model_version": self.model_version,
            "label_mode": self.label_mode,
            "labels": list(self.labels),
            "dataset_sha256": self.dataset_sha256,
            "metrics": dict(self.metrics),
            "tokenizer": dict(self.tokenizer),
            "created_at": self.created_at,
            "model_sha256": self.model_sha256,
            "parent": self.parent,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelManifest":
        if not isinstance(data, Mapping):
            raise QualityError("manifest 必须是对象")
        schema = str(data.get("schema") or MANIFEST_SCHEMA)
        if schema != MANIFEST_SCHEMA:
            raise QualityError(
                f"manifest schema 不兼容：{schema}（期望 {MANIFEST_SCHEMA}）",
                details={"expected": MANIFEST_SCHEMA},
            )
        labels = data.get("labels") or []
        if not isinstance(labels, list):
            raise QualityError("manifest.labels 必须是数组")
        return cls(
            model_version=str(data.get("model_version") or ""),
            label_mode=str(data.get("label_mode") or "quality"),
            labels=[str(item) for item in labels],
            dataset_sha256=str(data.get("dataset_sha256") or ""),
            metrics=dict(data.get("metrics") or {}),
            tokenizer=dict(data.get("tokenizer") or {}),
            created_at=str(data.get("created_at") or ""),
            model_sha256=str(data.get("model_sha256") or ""),
            parent=str(data.get("parent") or ""),
            schema=schema,
        )

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ModelManifest":
        target = Path(path)
        if not target.is_file():
            raise CheckpointError(f"manifest 不存在：{target}")
        try:
            return cls.from_dict(json.loads(target.read_text(encoding="utf-8")))
        except ValueError as exc:
            raise QualityError(f"manifest 无法解析：{exc}") from exc

    # ------------------------------------------------------------------
    @classmethod
    def from_meta(
        cls,
        meta: Mapping[str, Any],
        *,
        labels: Optional[List[str]] = None,
        tokenizer: Optional[Dict[str, Any]] = None,
    ) -> "ModelManifest":
        """把 ``ai.model_store`` 的 meta.json 投影成契约里的 manifest。"""
        meta = dict(meta or {})
        metrics = {
            key: meta[key]
            for key in ("val_accuracy", "test_accuracy", "accuracy", "samples", "train", "val", "test")
            if key in meta
        }
        if isinstance(meta.get("candidates"), dict):
            metrics["candidates"] = dict(meta["candidates"])
        return cls(
            model_version=str(meta.get("version") or ""),
            label_mode=str(meta.get("label_mode") or "quality"),
            labels=list(labels or meta.get("labels") or ["good", "bad"]),
            dataset_sha256=str(meta.get("dataset_sha256") or ""),
            metrics=metrics,
            tokenizer=dict(tokenizer or meta.get("tokenizer") or {"kind": "char"}),
            created_at=str(meta.get("saved_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
            model_sha256=str(meta.get("sha256") or ""),
            parent=str(meta.get("parent") or ""),
        )


def utc_stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


__all__ = ["ModelManifest", "utc_stamp"]
