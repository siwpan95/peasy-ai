#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""审计接地评测集的同源泄漏：8-gram 重叠 + 并查集聚类。

借 ai-dacao `tools/review_gold_candidates.py` 的口径（8-gram 重叠检测），
但多做一步：**按留出划分检查跨组同源**。

动机：`build_grounded_set.py` 的 cross 负例是「从另一段证据取一句」，
如果留出集的句子恰好出现在训练集的 cross 负例里，留出评估就是泄漏的。

    python tools/audit_grounded_set.py --cases eval/grounded_cases.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
from collections import Counter

NGRAM = 8


def norm(text: str) -> str:
    return "".join(str(text).split()).lower()


def grams(text: str, n: int = NGRAM) -> set:
    s = norm(text)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def clusters_of(texts: list, n: int = NGRAM) -> list:
    """按 n-gram 重叠做并查集，返回每个簇的下标列表。"""
    uf = UnionFind(len(texts))
    owner: dict = {}
    for index, text in enumerate(texts):
        for gram in grams(text, n):
            if gram in owner:
                uf.union(owner[gram], index)
            else:
                owner[gram] = index
    buckets: dict = {}
    for index in range(len(texts)):
        buckets.setdefault(uf.find(index), []).append(index)
    return list(buckets.values())


def holdout_evidences(rows: list, count: int = 4, seed: int = 20261207) -> set:
    evidences = sorted({row["evidence"] for row in rows})
    rng = random.Random(seed)
    shuffled = evidences[:]
    rng.shuffle(shuffled)
    return set(shuffled[:count])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="eval/grounded_cases.jsonl")
    parser.add_argument("--holdout", type=int, default=4)
    args = parser.parse_args()

    rows = [json.loads(line) for line in pathlib.Path(args.cases).read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    print(f"样本：{n} 条")

    # 1) 并查集：任意两条 output 共享 8-gram 即同簇
    owner: dict = {}
    uf = UnionFind(n)
    for index, row in enumerate(rows):
        for gram in grams(row["output"]):
            if gram in owner:
                uf.union(owner[gram], index)
            else:
                owner[gram] = index

    clusters: dict = Counter(uf.find(index) for index in range(n))
    sizes = sorted(clusters.values(), reverse=True)
    print(f"同源簇：{len(clusters)} 个，最大 {sizes[0]} 条，前五 {sizes[:5]}")

    groups = Counter()
    for size in sizes:
        groups["1 条（独立）" if size == 1 else ("2-3 条" if size <= 3 else "4 条以上")] += 1
    print("簇规模分布：" + "，".join(f"{k}={v}" for k, v in groups.items()))

    # 2) 跨留出组检查
    holdout = holdout_evidences(rows, args.holdout)
    train_idx = {i for i, row in enumerate(rows) if row["evidence"] not in holdout}
    test_idx = {i for i, row in enumerate(rows) if row["evidence"] in holdout}

    leaking_pairs = []
    root_train: dict = {}
    for index in train_idx:
        root_train.setdefault(uf.find(index), set()).add(index)
    for index in test_idx:
        root = uf.find(index)
        if root in root_train:
            leaking_pairs.append((index, sorted(root_train[root])))

    leaked_test = {index for index, _ in leaking_pairs}
    print()
    print(f"划分：训练 {len(train_idx)} / 留出 {len(test_idx)}（{args.holdout} 段证据）")
    print(f"跨组同源：留出集 {len(leaked_test)}/{len(test_idx)} 条与训练集共享 8-gram")

    if leaked_test:
        print()
        print("泄漏样例（留出 → 训练）：")
        for index, partners in leaking_pairs[:5]:
            test_row = rows[index]
            train_row = rows[partners[0]]
            print(f"  [{test_row['id']}] {test_row['kind']:<10} {test_row['output'][:34]}")
            print(f"      ↳ [{train_row['id']}] {train_row['kind']:<10} {train_row['output'][:34]}")

    # 3) kind 分布是否失衡
    print()
    kind_label = Counter((row["kind"], row["label"]) for row in rows)
    print("kind × label：")
    for (kind, label), count in sorted(kind_label.items()):
        print(f"  {kind:<10} label={label}  {count}")

    verdict = "存在跨组泄漏，留出评估需修正" if leaked_test else "未发现跨组泄漏"
    print()
    print(f"结论：{verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
