"""模型存储：版本、当前指针、基线比较与回滚。"""
from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import time
from pathlib import Path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def save(model, root: Path, meta: dict) -> dict:
    root = Path(root)
    versions = root / "versions"
    versions.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = versions / f"peasy-{stamp}.pkl"
    with target.open("wb") as handle:
        pickle.dump(model, handle)
    meta = {**meta, "version": stamp, "sha256": _digest(target), "saved_at": stamp}
    (root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copyfile(target, root / "current.pkl")
    return meta


def load_meta(root: Path) -> dict | None:
    path = Path(root) / "meta.json"
    return json.loads(path.read_text("utf-8")) if path.is_file() else None


def load_current(root: Path, trusted_root: Path | None = None):
    root = Path(root).resolve()
    if trusted_root is not None and not root.is_relative_to(Path(trusted_root).resolve()):
        raise ValueError(f"拒绝加载可信根之外的模型: {root}")
    path = root / "current.pkl"
    if not path.is_file():
        return None
    meta = load_meta(root) or {}
    expected = meta.get("sha256")
    actual = _digest(path)
    if expected and expected != actual:
        raise ValueError(f"模型哈希不匹配: 期望 {expected} 实际 {actual}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def rollback(root: Path) -> dict | None:
    root = Path(root)
    versions = sorted((root / "versions").glob("peasy-*.pkl"))
    meta = load_meta(root) or {}
    parent = meta.get("parent")
    previous = root / "versions" / f"peasy-{parent}.pkl" if parent else None
    if previous is None or not previous.is_file():
        if len(versions) < 2:
            return None
        previous = versions[-2]
    shutil.copyfile(previous, root / "current.pkl")
    meta = load_meta(root) or {}
    meta.update({"version": previous.stem.replace("peasy-", ""), "sha256": _digest(previous), "rolled_back": True})
    (root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta
