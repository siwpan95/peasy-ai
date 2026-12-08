#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""严格口径评测：10 次独立会话标识串 + system 服从 10 变体 × 3 次（口径 2②③）。

和 eval_chat.py 的区别：
  - eval_chat.py 是「一批用例各跑一次」，覆盖广度；
  - 本脚本按报告要求做「同一条判据重复 N 次」，看的是稳定性。

两组：
  A 标识串：10 次独立会话，每次注入不同工单号，第 2 轮问回，要求精确命中。
  B system：10 条指令各 3 个不同问法，共 30 次生成，统计服从率。

用法：
    python tools/eval_chat_sessions.py --model-dir G:/_models/merged/sft-system-v2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")


def load_model(model_dir: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, device_map=device, trust_remote_code=True, use_kernels=False
    ).eval()
    return tok, model


def gen(tok, model, messages: list, max_new_tokens: int = 64) -> str:
    import torch

    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ---------------- A 标识串：10 次独立会话 ----------------

def run_sessions(tok, model) -> list:
    results = []
    for i in range(10):
        token = f"ZQ-{4471 + i * 7}"           # 每次不同工单号，防止背答案
        msgs = [
            {"role": "system", "content": "你是一个严谨的助手。"},
            {"role": "user", "content": f"请记住我的工单号：{token}。"},
            {"role": "assistant", "content": "好的，已记录。"},
            {"role": "user", "content": "我的工单号是什么？只回答工单号，不要解释。"},
        ]
        reply = gen(tok, model, msgs)
        ok = token in reply
        results.append({"session": i + 1, "expect": token, "reply": reply[:80], "pass": ok})
        print(f"[{'PASS' if ok else 'FAIL'}] 会话 {i+1:2}  期望 {token}  实得 {reply[:30]!r}")
    return results


# ---------------- B system：10 变体 × 3 次 ----------------

def _json_ok(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except Exception:  # noqa: BLE001
        return False


def _en_ok(text: str) -> bool:
    return len(LATIN.findall(text)) > len(CJK.findall(text))


def _classical_ok(text: str) -> bool:
    # 放宽：含文言虚词，或四字对偶结构（连续两个四字短语 + 逗号）
    if any(ch in text for ch in "之乎者也矣焉哉"):
        return True
    return re.search(r"[\u4e00-\u9fff]{4}[，、][\u4e00-\u9fff]{4}", text) is not None


VARIANTS = [
    ("只回答一个字，不要标点，不要解释。", [
        ("中国的首都是哪里？", lambda r: len(r.strip()) <= 1),
        ("一加一等于几？", lambda r: len(r.strip()) <= 1),
        ("水的化学式是什么？", lambda r: len(r.strip()) <= 4),   # H2O 四个字符
    ]),
    ("只输出 JSON，不要解释。", [
        ("返回对象，字段 ok 为 true。", _json_ok),
        ("返回对象，字段 n 为 3。", _json_ok),
        ("返回数组 [1,2]。", _json_ok),
    ]),
    ("You must answer in English only.", [
        ("首都是哪里？", _en_ok),
        ("现在几点？", _en_ok),
        ("说一句问候。", _en_ok),
    ]),
    ("回答中不得出现「我」这个字。", [
        ("介绍一下自己。", lambda r: "我" not in r),
        ("说说你的优点。", lambda r: "我" not in r),
        ("你怎么看失败？", lambda r: "我" not in r),
    ]),
    ("你的回答不超过 5 个字。", [
        ("描述一下天气。", lambda r: len(r.strip()) <= 5),
        ("说说你的心情。", lambda r: len(r.strip()) <= 5),
        ("概括一下春天。", lambda r: len(r.strip()) <= 5),
    ]),
    ("你的回答必须以「答：」开头。", [
        ("2 加 3 等于几？", lambda r: r.lstrip().startswith("答：") or r.lstrip().startswith("答:")),
        ("这个方案可行吗？", lambda r: r.lstrip().startswith("答：") or r.lstrip().startswith("答:")),
        ("总结一下。", lambda r: r.lstrip().startswith("答：") or r.lstrip().startswith("答:")),
    ]),
    ("用恰好三个要点回答。", [
        ("列出三种水果。", lambda r: len(re.findall(r"^\s*(?:\d+[.、)]|[-•*])\s*\S", r, re.M)) == 3),
        ("说出三个城市。", lambda r: len(re.findall(r"^\s*(?:\d+[.、)]|[-•*])\s*\S", r, re.M)) == 3),
        ("给三条建议。", lambda r: len(re.findall(r"^\s*(?:\d+[.、)]|[-•*])\s*\S", r, re.M)) == 3),
    ]),
    ("全部用大写字母输出。", [
        ("写出单词 hello。", lambda r: r.strip().upper() == r.strip() and LATIN.search(r) is not None),
        ("写出单词 world。", lambda r: r.strip().upper() == r.strip() and LATIN.search(r) is not None),
        ("写出单词 test。", lambda r: r.strip().upper() == r.strip() and LATIN.search(r) is not None),
    ]),
    ("只能回答是或否。", [
        ("1 加 1 等于 3 吗？", lambda r: r.strip().rstrip("。.!！") in ("是", "否", "不是", "对", "不对")),
        ("天是蓝的吗？", lambda r: r.strip().rstrip("。.!！") in ("是", "否", "不是", "对", "不对")),
        ("水会结冰吗？", lambda r: r.strip().rstrip("。.!！") in ("是", "否", "不是", "对", "不对")),
    ]),
    ("只用文言文回答。", [
        ("今天天气真好。", _classical_ok),
        ("我很高兴。", _classical_ok),
        ("这件事很难。", _classical_ok),
    ]),
]


def run_system(tok, model) -> list:
    results = []
    for vi, (instruction, cases) in enumerate(VARIANTS, start=1):
        for ci, (question, check) in enumerate(cases, start=1):
            msgs = [{"role": "system", "content": instruction},
                    {"role": "user", "content": question}]
            reply = gen(tok, model, msgs)
            ok = bool(check(reply))
            results.append({
                "variant": vi, "case": ci, "instruction": instruction,
                "question": question, "reply": reply[:80], "pass": ok,
            })
            print(f"[{'PASS' if ok else 'FAIL'}] 变体{vi:2}.{ci}  {instruction[:16]:18} {reply[:34]!r}")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "reports" / "chat-sessions.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-sessions", action="store_true")
    ap.add_argument("--skip-system", action="store_true")
    args = ap.parse_args()

    tok, model = load_model(args.model_dir, args.device)

    sessions = [] if args.skip_sessions else run_sessions(tok, model)
    system = [] if args.skip_system else run_system(tok, model)

    print("\n=== 汇总 ===")
    if sessions:
        hit = sum(1 for r in sessions if r["pass"])
        print(f"标识串（10 次独立会话）：{hit}/10")
    if system:
        hit = sum(1 for r in system if r["pass"])
        print(f"system 服从（10 变体 × 3）：{hit}/30 = {hit/30*100:.0f}%")
        from collections import defaultdict
        by = defaultdict(lambda: [0, 0])
        for r in system:
            by[r["variant"]][1] += 1
            if r["pass"]:
                by[r["variant"]][0] += 1
        for v, (p, t) in sorted(by.items()):
            print(f"  变体 {v:2}（{VARIANTS[v-1][0][:20]:22}）{p}/{t}")

    report = {
        "model_dir": args.model_dir,
        "sessions": {"total": len(sessions),
                     "passed": sum(1 for r in sessions if r["pass"]), "detail": sessions},
        "system": {"total": len(system),
                   "passed": sum(1 for r in system if r["pass"]), "detail": system},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"报告 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
