#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""词法 + NLI 组合打分器对照。

    python tools/compare_combined.py \
        --model-dir "D:/.cache/modelscope/models/iic--nlp_structbert_nli_chinese-base/snapshots/master"

比的是「组合能不能同时吃到两边的强项」：
- 词法：overclaim（限定词）、number/entity（关键 token）
- NLI：negation（语义否定）

如果组合后困难子集 ≤ NLI 单项的 12/17，说明词法的信号被 NLI 覆盖了，
不值得为复杂度买单——那也是有效结论。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from easy_ai.evaluation.grounded import (  # noqa: E402
    CombinedSupport,
    IdfLexicalSupport,
    NLISupport,
    best_threshold,
    roc_auc,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="eval/grounded_cases.jsonl")
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in pathlib.Path(args.cases).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = [int(row["label"]) for row in rows]
    evidences = sorted({row["evidence"] for row in rows})
    print(f"数据：{len(rows)} 条 / {len(evidences)} 段证据")

    nli = NLISupport(args.model_dir)
    if not nli.available:
        print(f"模型不可用：{args.model_dir}", file=sys.stderr)
        return 2

    # NLI 只算一次，三种组合复用同一批分数，避免重复推理
    print("跑 NLI（只算一次）…")
    nli_scores = [nli.score(row["output"], row["evidence"]) for row in rows]

    lexical = IdfLexicalSupport(evidences)
    lex_scores = [lexical.score(row["output"], row["evidence"]) for row in rows]

    combined = {
        "min": [min(a, b) for a, b in zip(lex_scores, nli_scores)],
        "gate": [
            a if a <= 0.35 else min(a, b) for a, b in zip(lex_scores, nli_scores)
        ],
        "weighted0.7nli": [
            0.7 * b + 0.3 * a for a, b in zip(lex_scores, nli_scores)
        ],
    }

    print()
    print(f"{'方法':<16}{'AUC':>7}{'阈值':>8}{'F1':>7}")
    print("-" * 38)
    table = {
        "IDF 词法": lex_scores,
        "NLI base": nli_scores,
        **combined,
    }
    results = {}
    for name, scores in table.items():
        auc = roc_auc(scores, labels)
        threshold, f1 = best_threshold(scores, labels)
        results[name] = (scores, threshold)
        print(f"{name:<16}{auc:>7.4f}{threshold:>8.3f}{f1:>7.4f}")

    print()
    print("分类型准确率（各自最佳阈值）")
    kinds = sorted({row["kind"] for row in rows})
    header = f"{'类型':<12}" + "".join(f"{name:>16}" for name in results)
    print(header)
    print("-" * len(header))
    for kind in kinds:
        line = f"{kind:<12}"
        for name, (scores, threshold) in results.items():
            hits = total = 0
            for row, score in zip(rows, scores):
                if row["kind"] != kind:
                    continue
                total += 1
                hits += int((1 if score >= threshold else 0) == int(row["label"]))
            line += f"{(hits / total if total else 0):>16.1%}"
        print(line)

    hard = {"entity", "negation", "number", "overclaim"}
    print()
    print("困难子集（entity/negation/number/overclaim）")
    for name, (scores, threshold) in results.items():
        hits = total = 0
        for row, score in zip(rows, scores):
            if row["kind"] not in hard:
                continue
            total += 1
            hits += int((1 if score >= threshold else 0) == int(row["label"]))
        print(f"  {name:<16}{hits}/{total}（{hits / total:.1%}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
