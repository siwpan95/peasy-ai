#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练 BiLSTM + 注意力池化的接地判别器，并与无参基线对照。

回答一个问题：**可学习的序列模型，能不能区分「改了一个字的事实变化」和「换了个说法」？**

数据只有一百来条，所以按 evidence 分组做 3 折交叉验证——同一段证据不会同时出现在
训练集和测试集，避免背题。结论只当「机制是否值得投入」的判据，不当模型性能声明。

    python tools/train_grounded_lstm.py --cases eval/grounded_cases.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from audit_grounded_set import clusters_of  # noqa: E402

from easy_ai.evaluation.grounded import (  # noqa: E402
    IdfLexicalSupport,
    LexicalSupport,
    best_threshold,
    roc_auc,
)

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    print("需要 torch：python -m pip install torch", file=sys.stderr)
    raise SystemExit(2)

MAX_LEN = 96
PAD = 0


def char_ids(text: str, vocab: dict, max_len: int = MAX_LEN) -> list:
    ids = [vocab.get(ch, 1) for ch in text.lower()][:max_len]
    return ids + [PAD] * (max_len - len(ids))


def build_vocab(texts) -> dict:
    vocab = {"<pad>": 0, "<unk>": 1}
    for text in texts:
        for ch in text.lower():
            vocab.setdefault(ch, len(vocab))
    return vocab


class BiLSTMAttn(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 64, hidden: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Linear(4 * hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != PAD).float().unsqueeze(-1)
        out, _ = self.lstm(self.emb(x))
        scores = self.attn(out).squeeze(-1).masked_fill(mask.squeeze(-1) == 0, -1e9)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (out * weights).sum(dim=1)

    def forward(self, claim: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.encode(claim), self.encode(evidence)], dim=-1)).squeeze(-1)


def train_one(train_rows, test_rows, vocab, epochs: int = 80, seed: int = 0) -> list:
    torch.manual_seed(seed)
    random.seed(seed)
    model = BiLSTMAttn(len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    claims = torch.tensor([char_ids(row["output"], vocab) for row in train_rows])
    evidences = torch.tensor([char_ids(row["evidence"], vocab) for row in train_rows])
    labels = torch.tensor([float(row["label"]) for row in train_rows])

    model.train()
    for _ in range(epochs):
        permutation = torch.randperm(len(train_rows))
        for start in range(0, len(train_rows), 16):
            index = permutation[start:start + 16]
            optimizer.zero_grad()
            logits = model(claims[index], evidences[index])
            loss = loss_fn(logits, labels[index])
            loss.backward()
            optimizer.step()

    model.eval()

    def _scores(items) -> list:
        out = []
        with torch.no_grad():
            for row in items:
                claim = torch.tensor([char_ids(row["output"], vocab)])
                evidence = torch.tensor([char_ids(row["evidence"], vocab)])
                out.append(torch.sigmoid(model(claim, evidence)).item())
        return out

    # 训练集自评：用来区分「实现有 bug」和「就是过拟合」。前者训练集也拟合不了，
    # 后者训练集接近 1.0、留出集崩掉。
    train_scores = _scores(train_rows)
    return _scores(test_rows), train_scores


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="eval/grounded_cases.jsonl")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in pathlib.Path(args.cases).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evidences = sorted({row["evidence"] for row in rows})

    # 划分必须按「8-gram 同源簇」而不是按 evidence 字段：
    # cross 负例是「从另一段证据取一句」，按 evidence 分会让留出句提前出现在训练集，
    # 实测 23/23 条全部泄漏（见 tools/audit_grounded_set.py）。
    clusters = clusters_of([row["output"] for row in rows])
    rng = random.Random(20261207)
    rng.shuffle(clusters)
    test_target = max(1, len(rows) // 4)

    train_rows: list = []
    test_rows: list = []
    for cluster in clusters:
        bucket = test_rows if len(test_rows) < test_target else train_rows
        bucket.extend(rows[index] for index in cluster)

    print(
        f"数据：{len(rows)} 条 / {len(clusters)} 个同源簇"
        f"（最大簇 {max(len(item) for item in clusters)} 条）"
    )
    print(f"划分：训练 {len(train_rows)} / 测试 {len(test_rows)}（按 8-gram 簇，防泄漏）")

    # 字符词表在全部文本上构建：它不看标签，不构成泄漏；只看训练集会让
    # 测试集的证据全变成 <unk>，等于故意把模型弄瞎。
    vocab = build_vocab([row["output"] for row in rows] + [row["evidence"] for row in rows])
    scores_lstm, scores_train = train_one(train_rows, test_rows, vocab, epochs=args.epochs, seed=0)
    print(
        "  训练集自评 AUC："
        f"{roc_auc(scores_train, [int(row['label']) for row in train_rows]):.4f}"
        "（接近 1.0 说明是过拟合，不是实现 bug）"
    )

    labels = [int(row["label"]) for row in test_rows]
    idf = IdfLexicalSupport(evidences)
    lexical = LexicalSupport()

    print()
    print(f"{'方法':<14}{'AUC':>7}{'阈值':>8}{'F1':>7}")
    print("-" * 36)
    results = {}
    for name, scores in (
        ("词法覆盖率", [lexical.score(row["output"], row["evidence"]) for row in test_rows]),
        ("IDF 词法", [idf.score(row["output"], row["evidence"]) for row in test_rows]),
        ("BiLSTM+注意力", scores_lstm),
    ):
        auc = roc_auc(scores, labels)
        threshold, f1 = best_threshold(scores, labels)
        results[name] = (scores, threshold)
        print(f"{name:<14}{auc:>7.4f}{threshold:>8.3f}{f1:>7.4f}")

    print()
    print("困难子集准确率（entity / negation / number / overclaim）")
    hard = {"entity", "negation", "number", "overclaim"}
    for name, (scores, threshold) in results.items():
        hits = total = 0
        for row, score in zip(test_rows, scores):
            if row["kind"] not in hard:
                continue
            total += 1
            hits += int((1 if score >= threshold else 0) == int(row["label"]))
        rate = f"{hits / total:.1%}" if total else "n/a"
        print(f"  {name:<14}{hits}/{total}（{rate}）")

    print()
    print("注意：一百来条数据只够判断机制方向，不够支撑模型性能结论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
