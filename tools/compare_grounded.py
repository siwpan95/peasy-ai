#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对照三种接地打分器：词法 / IDF 词法 / 无参注意力。

    python tools/compare_grounded.py --cases eval/grounded_cases.jsonl

只报三个数：AUC（排序能力）、最佳阈值下的 F1、分类型准确率。
不写「效果显著」——差异不到 5 个百分点就算没差异。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from easy_ai.evaluation.grounded import (  # noqa: E402
    AttentionSupport,
    IdfLexicalSupport,
    LexicalSupport,
    best_threshold,
    roc_auc,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="eval/grounded_cases.jsonl")
    args = parser.parse_args()

    path = pathlib.Path(args.cases)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = [int(row["label"]) for row in rows]
    evidence_pool = sorted({row["evidence"] for row in rows})

    idf = IdfLexicalSupport(evidence_pool)
    scorers = {
        "词法覆盖率": LexicalSupport(),
        "IDF 词法": idf,
        "无参注意力": AttentionSupport(idf),
    }

    print(f"数据集：{path}（{len(rows)} 条，正 {sum(labels)} / 负 {len(labels) - sum(labels)}）")
    print()
    print(f"{'打分器':<12}{'AUC':>7}{'最佳阈值':>9}{'F1':>7}")
    print("-" * 36)

    details = {}
    for name, scorer in scorers.items():
        scores = [scorer.score(row["output"], row["evidence"]) for row in rows]
        auc = roc_auc(scores, labels)
        threshold, f1 = best_threshold(scores, labels)
        details[name] = (scores, threshold)
        print(f"{name:<12}{auc:>7.4f}{threshold:>9.3f}{f1:>7.4f}")

    print()
    print("分类型准确率（用各自最佳阈值）")
    kinds = sorted({row["kind"] for row in rows})
    header = f"{'类型':<10}" + "".join(f"{name:>12}" for name in scorers)
    print(header)
    print("-" * len(header.encode("gbk", errors="ignore")) if False else "-" * 46)
    for kind in kinds:
        line = f"{kind:<10}"
        for name, scorer in scorers.items():
            scores, threshold = details[name]
            hits = total = 0
            for row, score in zip(rows, scores):
                if row["kind"] != kind:
                    continue
                total += 1
                predicted = 1 if score >= threshold else 0
                hits += int(predicted == int(row["label"]))
            line += f"{(hits / total if total else 0):>12.1%}"
        print(line)

    print()
    print("说明：")
    print("- AUC 衡量排序能力，与阈值无关；F1 取各自最优阈值，别跨行直接比 F1。")
    print("- number / entity / negation 三类是「措辞几乎没变、事实变了」，最能区分方法。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
