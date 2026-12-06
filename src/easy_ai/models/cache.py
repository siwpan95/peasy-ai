"""本地模型缓存发现与探测（HF / ModelScope 双来源，零三方依赖）。

设计原则：

- **不烤盘符**：默认根目录走 ``HF_HOME`` / ``MODELSCOPE_CACHE`` 环境变量，
  未设置时用各平台的标准缓存位置（``~/.cache``），代码里没有本机绝对路径；
- **完整度诚实**：ModelScope 下载中断会把文件写成 ``*.incomplete``，
  ``HF`` 缓存则可能是空 blob。探测器逐项检查并把结果写进 ``incomplete``，
  ``ready`` 仅在有真实权重且无残留时为真——残缺缓存不会被当成"可用模型"；
- **类型推断可解释**：``kind`` 由目录里的文件名推断，附带 ``notes`` 说明依据，
  不靠 repo 名猜；
- **可复现**：输出是可序列化的 dataclass，CLI ``peasy-ai model cache --json``
  直接落台账。

典型用法::

    from easy_ai.models.cache import discover, resolve_cached_model

    rows = discover()                       # 扫两份缓存
    path = resolve_cached_model("qwen/Qwen2.5-0.5B")   # 拿就绪快照目录
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

ENV_HF_HOME = "HF_HOME"
ENV_MODELSCOPE_CACHE = "MODELSCOPE_CACHE"

# 权重文件后缀（含分片）；tokenizer / 配置不算权重
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pth", ".pt", ".pdiparams", ".onnx")
_INCOMPLETE_SUFFIX = ".incomplete"


@dataclass
class ModelSnapshot:
    """一个缓存快照的探测结果（纯数据，可直接 asdict 落 JSON）。"""

    source: str  # "hf" | "modelscope"
    repo: str  # "namespace/name"
    snapshot: str  # 快照 revision 或 "master"
    path: str  # 快照目录（绝对路径由调用方决定要不要写进台账）
    files: list[str] = field(default_factory=list)  # 相对路径，排序
    weight_files: list[str] = field(default_factory=list)
    size_bytes: int = 0
    incomplete: list[str] = field(default_factory=list)
    kind: str = "unknown"  # causal_lm | pdf_bundle | audio_sep | unknown
    ready: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _env_or_cache_root(env_name: str, fallback_tail: str) -> Path:
    """环境变量指向缓存顶层；标准布局下再进一层（hub / models）。

    同时兼容「环境变量直接指到 hub / models 层」：若顶层下没有标准子目录，
    但顶层自身就长得像缓存根（含 ``models--*`` / ``*--*`` 仓库目录），就直接用它。
    """
    env = os.environ.get(env_name)
    xdg = os.environ.get("XDG_CACHE_HOME")
    if env:
        base = Path(env).expanduser()
    else:
        cache_home = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
        base = cache_home / fallback_tail.split("/")[0]
    nested = base / fallback_tail.split("/")[-1]
    if nested.is_dir():
        return nested
    if base.is_dir():
        for candidate in base.iterdir():
            if candidate.is_dir() and "--" in candidate.name:
                return base
    return nested


def _default_hf_root() -> Path:
    return _env_or_cache_root(ENV_HF_HOME, "huggingface/hub")


def _default_ms_root() -> Path:
    return _env_or_cache_root(ENV_MODELSCOPE_CACHE, "modelscope/models")


def default_roots() -> list[tuple[str, Path]]:
    """返回 ``(source, root)`` 列表：HF 的 hub 根 + ModelScope 的 models 根。"""
    return [("hf", _default_hf_root()), ("modelscope", _default_ms_root())]


def _decode_repo(dirname: str) -> str:
    """``models--adefossez--HTDemucs`` → ``adefossez/HTDemucs``。

    模型名里可能带 ``--``，只在第一个双横线处切开。
    """
    if dirname.startswith("models--"):
        dirname = dirname[len("models--"):]
    if "--" in dirname:
        namespace, name = dirname.split("--", 1)
        return f"{namespace}/{name}"
    return dirname


def _classify(files: Iterable[str]) -> tuple[str, list[str]]:
    """按文件清单推断模型类型，返回 ``(kind, notes)``。"""
    names = list(files)
    low = [f.lower() for f in names]
    notes: list[str] = []
    has_config = any(n.endswith("config.json") for n in low)
    if "model.safetensors" in low or any(n.startswith("model-") and n.endswith(".safetensors") for n in low):
        notes.append("发现 model.safetensors 分片")
    if any(n.startswith("tokenizer") for n in low) and has_config:
        notes.append("config.json + tokenizer → 生成式底座")
        return "causal_lm", notes
    if any("/models/layout/" in n or n.startswith("models/layout/") for n in low) and any(
        n.endswith(".pdiparams") for n in low
    ):
        notes.append("models/Layout + Paddle 推理参数 → 文档解析 Bundle")
        return "pdf_bundle", notes
    if any(n.endswith(".yaml") for n in low) and any(n.endswith(".safetensors") for n in low):
        notes.append("yaml + safetensors → demucs 风格音频分离权重")
        return "audio_sep", notes
    if has_config:
        notes.append("仅有 config.json，权重形态未识别")
    return "unknown", notes


def inspect_snapshot(source: str, repo: str, revision: str, path: Path) -> ModelSnapshot:
    """探测单个快照目录；不存在时返回空记录（不抛异常，便于批量台账）。"""
    row = ModelSnapshot(source=source, repo=repo, snapshot=revision, path=str(path))
    if not path.is_dir():
        row.notes.append("快照目录不存在")
        return row
    files: list[str] = []
    for item in path.rglob("*"):
        if item.is_file():
            files.append(item.relative_to(path).as_posix())
    files.sort()
    row.files = files
    row.incomplete = [f for f in files if f.endswith(_INCOMPLETE_SUFFIX)]
    weights = [f for f in files if f.endswith(_WEIGHT_SUFFIXES) and not f.endswith(_INCOMPLETE_SUFFIX)]
    row.weight_files = weights
    row.size_bytes = sum((path / f).stat().st_size for f in files)
    row.kind, row.notes = _classify(files)
    # 真实权重 = 至少有一个非空权重文件；残缺标记为不完整
    real = [f for f in weights if (path / f).stat().st_size > 0]
    row.ready = bool(real) and not row.incomplete
    if not real:
        row.notes.append("没有非空权重文件")
    if row.incomplete:
        row.notes.append(f"发现 {len(row.incomplete)} 个 .incomplete 残留")
    return row


def scan_source(source: str, root: Path) -> list[ModelSnapshot]:
    """扫描一个缓存根；HF 取 ``models--*`` 目录，ModelScope 取 ``models/*``。"""
    if not root.is_dir():
        return []
    if source == "hf":
        candidates = [(p.name, p / "snapshots") for p in root.iterdir()
                      if p.is_dir() and p.name.startswith("models--")]
    elif source == "modelscope":
        candidates = [(p.name, p / "snapshots") for p in root.iterdir()
                      if p.is_dir() and not p.name.startswith(".")]
    else:
        raise ValueError(f"未知来源：{source}（只支持 hf / modelscope）")
    rows: list[ModelSnapshot] = []
    for dirname, snapshots in candidates:
        repo = _decode_repo(dirname)
        if not snapshots.is_dir():
            continue
        for rev_dir in sorted(snapshots.iterdir()):
            if rev_dir.is_dir():
                rows.append(inspect_snapshot(source, repo, rev_dir.name, rev_dir))
    return rows


def discover(roots: Iterable[tuple[str, Path]] | None = None) -> list[ModelSnapshot]:
    """扫描全部缓存；默认走环境变量/标准位置。"""
    result: list[ModelSnapshot] = []
    for source, root in roots if roots is not None else default_roots():
        result.extend(scan_source(source, root))
    result.sort(key=lambda r: (r.source, r.repo, r.snapshot))
    return result


def resolve_cached_model(
    repo: str, *, kind: str | None = None, source: str | None = None,
    roots: Iterable[tuple[str, Path]] | None = None,
) -> Path | None:
    """找到就绪快照目录；找不到返回 ``None``（不抛异常，让调用方降级）。

    精确匹配 repo（大小写不敏感），可按 ``kind`` / ``source`` 收窄。
    """
    target = repo.lower().replace("\\", "/")
    for row in discover(roots):
        if row.repo.lower() != target or not row.ready:
            continue
        if kind and row.kind != kind:
            continue
        if source and row.source != source:
            continue
        return Path(row.path)
    return None


__all__ = [
    "ENV_HF_HOME", "ENV_MODELSCOPE_CACHE", "ModelSnapshot",
    "default_roots", "discover", "inspect_snapshot", "resolve_cached_model", "scan_source",
]
