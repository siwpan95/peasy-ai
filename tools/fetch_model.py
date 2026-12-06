#!/usr/bin/env python3
"""ModelScope 模型下载薄壳（peasy-ai A1，2026-12-06）。

用法：
    python tools/fetch_model.py Qwen/Qwen3-Embedding-0.6B
    python tools/fetch_model.py Qwen/Qwen3-4B-Instruct-2507 --dir D:/models/modelscope

默认落盘 <repo>/../_models/modelscope/<owner>__<name>（与仓分离，不入库）。
HANDOFF 口径：国内下载优先 ModelScope；来源标注 HF / ModelScope 二选一。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = REPO_ROOT.parent / "_models" / "modelscope"


def main() -> int:
    ap = argparse.ArgumentParser(description="ModelScope snapshot downloader")
    ap.add_argument("model_id", help="e.g. Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--dir", default=str(DEFAULT_ROOT), help="download root (default: sibling _models dir)")
    ap.add_argument("--revision", default=None, help="snapshot revision (default: master)")
    args = ap.parse_args()

    target = Path(args.dir) / args.model_id.replace("/", "__")
    # 完整性判据：config.json + 正式权重（*.safetensors 或 *.bin，排除 .incomplete 断点文件）。
    # 下载中断时 config.json 可能已落盘而权重停在 .incomplete——只查 config 会误判。
    if (target / "config.json").is_file():
        weights_ok = any(
            p.is_file() and not p.name.endswith(".incomplete")
            for pattern in ("*.safetensors", "*.bin")
            for p in target.glob(pattern)
        )
        if weights_ok:
            print(f"[skip] already present: {target}")
            print(str(target))
            return 0
        print(f"[resume] config present but weights incomplete: {target}")

    try:
        from modelscope import snapshot_download
    except ImportError:
        print("modelscope 未安装：pip install modelscope（或 peasy-ai[download]）", file=sys.stderr)
        return 2

    print(f"[download] {args.model_id} -> {target}")
    path = snapshot_download(
        args.model_id,
        local_dir=str(target),
        revision=args.revision,
    )
    print(f"[done] {path}")
    # 三件套自检（hf_local 的最低要求）
    p = Path(path)
    missing = [n for n in ("config.json",) if not (p / n).is_file()]
    has_weight = any(p.glob("*.safetensors")) or any(p.glob("*.gguf"))
    if missing or not has_weight:
        print(f"[warn] 快照不完整：缺 {missing or '权重文件'}", file=sys.stderr)
        return 1
    print("[ok] config.json + 权重齐，可作 PEASY_HF_MODEL_DIR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
