#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用真 NLI 模型跑接地评测，与 IDF 词法基线对照。

    python tools/compare_nli.py --model-dir "D:/.cache/modelscope/models/iic--nlp_structbert_nli_chinese-tiny/snapshots/master"

看的是困难子集（entity / negation / number / overclaim）——词法在这四类上几乎全错，
NLI 要证明自己值钱，就得在这四类上赢，总 AUC 高一点不算数。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from easy_ai.evaluation.grounded import (  # noqa: E402
    IdfLexicalSupport,
    NLISupport,
    NLIUnavailable,
    best_threshold,
    roc_auc,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="eval/grounded_cases.jsonl")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--entail-index", type=int, default=None)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in pathlib.Path(args.cases).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = [int(row["label"]) for row in rows]
    evidences = sorted({row["evidence"] for row in rows})
    print(f"数据：{len(rows)} 条 / {len(evidences)} 段证据 | {dict(Counter(row['kind'] for row in rows))}")

    scorer = NLISupport(args.model_dir, entail_index=args.entail_index)
    if not scorer.available:
        print(f"模型不可用：{args.model_dir}", file=sys.stderr)
        return 2

    try:
        probe = scorer.score("北京是首都。", "北京是中国的首都。")
        print(f"探针：短句被长句蕴含 → 蕴含概率 {probe:.3f}")
    except NLIUnavailable as exc:
        print(f"加载失败：{exc}", file=sys.stderr)
        return 2

    nli_scores = []
    for index, row in enumerate(rows, 1):
        nli_scores.append(scorer.score(row["output"], row["evidence"]))
        if index % 25 == 0:
            print(f"  已跑 {index}/{len(rows)}")

    lexical = IdfLexicalSupport(evidences)
    lex_scores = [lexical.score(row["output"], row["evidence"]) for row in rows]

    print()
    print(f"{'方法':<14}{'AUC':>7}{'阈值':>8}{'F1':>7}")
    print("-" * 36)
    results = {}
    for name, scores in (("IDF 词法", lex_scores), ("NLI", nli_scores)):
        auc = roc_auc(scores, labels)
        threshold, f1 = best_threshold(scores, labels)
        results[name] = (scores, threshold)
        print(f"{name:<14}{auc:>7.4f}{threshold:>8.3f}{f1:>7.4f}")

    print()
    print("分类型准确率（各自最佳阈值）")
    kinds = sorted({row["kind"] for row in rows})
    header = f"{'类型':<12}" + "".join(f"{name:>10}" for name in results)
    print(header)
    print("-" * 34)
    for kind in kinds:
        line = f"{kind:<12}"
        for name, (scores, threshold) in results.items():
            hits = total = 0
            for row, score in zip(rows, scores):
                if row["kind"] != kind:
                    continue
                total += 1
                hits += int((1 if score >= threshold else 0) == int(row["label"]))
            line += f"{(hits / total if total else 0):>10.1%}"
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
        print(f"  {name:<12}{hits}/{total}（{hits / total:.1%}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
