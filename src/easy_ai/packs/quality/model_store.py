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


def save(model, root: Path, meta: dict, promote: bool = True) -> dict:
    """保存模型。

    ``promote=False`` 时只写 ``versions/`` 与 ``meta.json``，**不动 current.pkl**。
    用途：调用方想先拿候选模型去自己的评测集上量一次，再决定要不要晋级
    （ai-dacao 的金标门就是这种用法）。不这样做的话，`train()` 一返回模型就已经
    成了现役，调用方没有「先评估再上线」的机会。
    """
    root = Path(root)
    versions = root / "versions"
    versions.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    # 同一秒内连续训练会撞名：撞了就加序号，否则后一次会覆盖前一次的 pkl，
    # 而 meta 里的 sha256 指向被覆盖后的文件，历史版本直接丢失。
    target = versions / f"peasy-{stamp}.pkl"
    suffix = 1
    while target.exists():
        suffix += 1
        stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{suffix}"
        target = versions / f"peasy-{stamp}.pkl"
    with target.open("wb") as handle:
        pickle.dump(model, handle)
    meta = {**meta, "version": stamp, "sha256": _digest(target), "saved_at": stamp}
    if not promote:
        # meta.json 描述的是 current，候选不能改它 —— 改了会让 current 的 sha256
        # 与 current.pkl 对不上，下一次 load_current 直接哈希校验失败。
        # 候选只落 versions/，版本号由返回值带给调用方。
        return {**meta, "promoted": False, "candidate": True}
    (root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copyfile(target, root / "current.pkl")
    return {**meta, "promoted": True}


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


def load_version(root: Path, version: str):
    """按版本号加载模型（不动 current）。用于「先评估候选，再决定晋级」。"""
    target = Path(root) / "versions" / f"peasy-{version}.pkl"
    if not target.is_file():
        return None
    with target.open("rb") as handle:
        return pickle.load(handle)


def promote(root: Path, version: str) -> dict | None:
    """把指定版本切为现役。候选模型先评估、后上线的第二步。"""
    root = Path(root)
    target = root / "versions" / f"peasy-{version}.pkl"
    if not target.is_file():
        return None
    meta = load_meta(root) or {}
    parent = meta.get("version")
    meta.update({
        "version": version,
        "sha256": _digest(target),
        "promoted": True,
        "parent": parent,
        "promoted_at": time.strftime("%Y%m%d-%H%M%S"),
    })
    meta.pop("candidate_version", None)
    (root / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copyfile(target, root / "current.pkl")
    return meta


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
