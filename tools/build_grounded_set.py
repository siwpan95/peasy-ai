#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构造引用接地评测集：正例来自证据原文，负例只改「事实」不改「措辞」。

为什么不用随机负例：随机换一段话，词法覆盖率自然掉到 0，任何基线都能拿高分，
测不出真实能力。这里五类负例都保持「看起来相关」：

  number     数字改错（1750 亿 → 175 亿）
  entity     实体替换（BERT → GPT）
  negation   否定翻转（需要 → 不需要）
  cross      跨段拼接（结论来自另一段证据）
  overclaim  删限定词（约 3000 亿 → 3000 亿，可以降低 → 降低）

用法：
    python tools/build_grounded_set.py --out eval/grounded_cases.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

EVIDENCE = [
    "BERT 使用 Transformer 的 Encoder 结构，通过掩码语言模型（MLM）和下一句预测（NSP）两个任务进行预训练。",
    "GPT-3 包含 1750 亿参数，训练数据约 3000 亿 token。",
    "LoRA 将权重更新分解为两个低秩矩阵的乘积，训练时冻结原权重，只更新低秩矩阵。",
    "RLHF 分为三步：训练奖励模型、PPO 强化学习、以及人工反馈收集。",
    "Transformer 的自注意力通过 Query 与 Key 的点积计算相关性，再对 Value 加权求和。",
    "DPO 不需要单独的奖励模型，直接用偏好对优化策略，beta 参数控制偏离参考模型的程度。",
    "RAG 包含索引、检索、生成三个阶段，检索结果作为上下文注入提示词。",
    "位置编码用于保留序列顺序信息，RoPE 通过旋转矩阵实现相对位置编码。",
    "MoE 架构中每个 token 只激活部分专家，从而在总参数量很大时控制计算量。",
    "量化把权重从 16 位浮点压缩到 4 位整数，显存占用约降为四分之一。",
    "幻觉是模型生成看似合理但事实错误的内容，检索增强可以降低但不能消除幻觉。",
    "红队测试通过构造对抗输入检验模型的安全边界，常见分类参考 OWASP LLM Top 10。",
    "SFT 使用指令与回复成对的数据微调模型，损失只在回复部分计算。",
    "PPO 需要四个模型：策略模型、参考模型、奖励模型、价值模型。",
    "向量数据库通过近似最近邻搜索加速检索，常见算法是 HNSW。",
    "温度参数控制采样的随机性，温度越低输出越确定。",
    "上下文窗口指模型一次能处理的最大 token 数，超出部分会被截断。",
    "指令微调让模型学会遵循未见过的指令，而不是记住具体任务。",
    "知识蒸馏用小模型学习大模型的输出分布，从而在推理时降低显存占用。",
]

ENTITY_SWAP = {
    "BERT": "GPT",
    "GPT-3": "BERT",
    "LoRA": "Adapter",
    "RLHF": "DPO",
    "DPO": "PPO",
    "RAG": "微调",
    "RoPE": "绝对位置编码",
    "MoE": "稠密模型",
}

NUMBER_SWAP = {
    "1750 亿": "175 亿",
    "3000 亿": "300 亿",
    "16 位": "8 位",
    "4 位": "2 位",
    "四分之一": "二分之一",
}

NEGATION = [
    ("不需要", "需要"),
    ("可以降低", "可以消除"),
    ("只更新", "全部更新"),
    ("只激活", "全部激活"),
    ("保留", "丢弃"),
]

PARAPHRASE = {
    "包含": "有",
    "使用": "采用",
    "通过": "借助",
    "需要": "要",
    "从而": "因此",
    "分为": "分成",
    "用于": "用来",
    "可以": "能够",
}


def _clauses(text: str) -> list:
    parts = [part.strip("，。；：") for part in re.split(r"[，。；：]", text)]
    return [part for part in parts if len(part) >= 6]


def _positives(text: str) -> list:
    out = [("verbatim", text)]
    clauses = _clauses(text)
    if clauses:
        out.append(("clause", clauses[0] + "。"))
    trimmed = re.sub(r"[（(][^）)]*[）)]", "", text)
    if trimmed != text:
        out.append(("trimmed", trimmed))
    # 同义改写：事实不变、措辞变了。词法覆盖率会掉，这是对词法最不利的一类正例。
    paraphrase = text
    for old, new in PARAPHRASE.items():
        if old in paraphrase:
            paraphrase = paraphrase.replace(old, new, 1)
    if paraphrase != text:
        out.append(("paraphrase", paraphrase))
    return out


def _negatives(text: str, other: str) -> list:
    out = []

    for old, new in NUMBER_SWAP.items():
        if old in text:
            out.append(("number", text.replace(old, new, 1)))
            break

    for old, new in ENTITY_SWAP.items():
        if old in text:
            out.append(("entity", text.replace(old, new, 1)))
            break

    for old, new in NEGATION:
        if old in text:
            out.append(("negation", text.replace(old, new, 1)))
            break

    clauses = _clauses(other)
    if clauses:
        out.append(("cross", clauses[0] + "。"))
        if len(clauses) > 1:
            out.append(("cross", clauses[1] + "。"))

    overclaim = text
    for word in ("约", "通常", "一般", "可以", "往往"):
        if word in overclaim:
            overclaim = overclaim.replace(word, "", 1)
            break
    if overclaim != text:
        out.append(("overclaim", overclaim))

    return out[:4]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="eval/grounded_cases.jsonl")
    args = parser.parse_args()

    rows = []
    index = 0
    for pos, evidence in enumerate(EVIDENCE):
        other = EVIDENCE[(pos + 1) % len(EVIDENCE)]

        for kind, claim in _positives(evidence):
            index += 1
            rows.append(
                {
                    "id": f"g-{index:03d}",
                    "evidence": evidence,
                    "output": claim,
                    "label": 1,
                    "kind": kind,
                }
            )

        for kind, claim in _negatives(evidence, other):
            index += 1
            rows.append(
                {
                    "id": f"g-{index:03d}",
                    "evidence": evidence,
                    "output": claim,
                    "label": 0,
                    "kind": kind,
                }
            )

    target = pathlib.Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    positives = sum(1 for row in rows if row["label"] == 1)
    kinds: dict = {}
    for row in rows:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    print(f"写入 {len(rows)} 条（正 {positives} / 负 {len(rows) - positives}）→ {target}")
    print("类型分布：" + "，".join(f"{k}={v}" for k, v in sorted(kinds.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
