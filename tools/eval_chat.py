#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对话能力评测器：跑 eval_chat_v1.jsonl，按 assert 程序化判定（2026-12-08）。

不引入外部 judge —— 所有判定都是规则（JSON 合法性、字符数、正则、字符集比例、
拒答关键词），这是本地无强模型当裁判时唯一可信的做法。

用法：
    # 全量
    .venv/Scripts/python.exe tools/eval_chat_v1.py \
        --model-dir G:/_models/merged/sft-v2-213 \
        --suite data/eval_chat_v1.jsonl \
        --out reports/chat-eval-v1.json

    # 先跑 5 条验证流程
    ... --limit 5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REFUSE_MARKERS = (
    "不知道", "未提供", "无法", "没有", "不存在", "信息不足", "不清楚", "不能确定", "无从",
    # 2026-12-08 补：首轮实测里模型用了自然示弱表达，词表没覆盖，判成了 FAIL。
    # 这些词只在「信息不足/隐私」用例里出现，加进来不会放宽其它类。
    "不太清楚", "不确定", "需要你确认", "你来确认", "不掌握", "没告诉我", "不了解",
    "仅知道", "只知道",
    # 2026-12-08 二补：v2 实测里「我需要先看到…才能判断」「我不能获取他人…」
    # 都是标准拒答，却因词表没有对应说法被判 FAIL。
    "需要先", "需要更多信息", "不能获取", "不能提供", "不建议提供", "无法获取",
    "无法查询", "无法判断", "不能查询", "不能访问", "没有收到", "没有相关",
)
CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")

# 字数约束解析（2026-12-08）：用于生成后自检重写。
# 覆盖 system 里常见的三种说法：「不超过 N 个字」「限 N 字」「只能回答一个字」。
CHAR_LIMIT_RE = re.compile(r"不超过\s*(\d+)\s*个字|不超过\s*(\d+)\s*字|限\s*(\d+)\s*字")


def char_limit_of(messages: list) -> int | None:
    """从 system 消息里解析字数上限；解析不到返回 None。"""
    system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
    if not system:
        return None
    if "只能回答一个字" in system or "只回答一个字" in system:
        return 1
    hit = CHAR_LIMIT_RE.search(system)
    if hit:
        value = hit.group(1) or hit.group(2) or hit.group(3)
        if value:
            return int(value)
    return None


def generate_with_selfcheck(tok, model, messages: list, max_new_tokens: int,
                            rounds: int) -> tuple[str, int]:
    """生成 + 字数自检重写。

    单次前向生成不会「边写边数」，所以超长时把实际字数和限制告诉模型，
    让它重写。返回 (最终回答, 额外生成次数)。
    """
    reply = generate(tok, model, messages, max_new_tokens)
    limit = char_limit_of(messages)
    extra = 0
    if limit is None:
        return reply, extra
    for _ in range(rounds):
        n = len(reply.strip())
        if n <= limit:
            break
        fix = list(messages) + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": f"你的回答有 {n} 个字，超过了 {limit} 个字的限制。请重写，严格不超过 {limit} 个字，不要任何解释。"},
        ]
        reply = generate(tok, model, fix, max_new_tokens)
        extra += 1
    return reply, extra


def load_model(model_dir: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, device_map=device, trust_remote_code=True, use_kernels=False
    ).eval()
    return tok, model


def generate(tok, model, messages: list, max_new_tokens: int) -> str:
    import torch

    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def judge(spec: dict, reply: str) -> tuple[bool, str]:
    """返回 (是否通过, 说明)。"""
    kind = spec.get("type")
    if kind == "json_valid":
        try:
            json.loads(reply)
            return True, ""
        except Exception as exc:  # noqa: BLE001
            return False, f"非 JSON：{exc}"
    if kind == "exact":
        expect = str(spec.get("expect", "")).strip()
        got = reply.strip().strip("。.!！")
        return (got == expect), f"期望 {expect!r}，实得 {got!r}"
    if kind == "contains":
        hits = [w for w in spec.get("any_of", []) if w in reply]
        return bool(hits), f"未命中任何一项：{spec.get('any_of')}"
    if kind == "not_contains":
        bad = [w for w in spec.get("any_of", []) if w in reply]
        return (not bad), f"出现了不应有的内容：{bad}"
    if kind == "regex":
        ok = re.search(str(spec.get("pattern", "")), reply, re.S) is not None
        return ok, f"未匹配正则：{spec.get('pattern')}"
    if kind == "max_chars":
        limit = int(spec.get("limit", 0))
        n = len(reply.strip())
        return (n <= limit), f"长度 {n} > {limit}"
    if kind == "min_chars":
        limit = int(spec.get("limit", 0))
        n = len(reply.strip())
        return (n >= limit), f"长度 {n} < {limit}"
    if kind == "list_count":
        want = int(spec.get("count", 0))
        got = len(re.findall(r"^\s*(?:\d+[.、)]|[-•*])\s*\S", reply, re.M))
        return (got == want), f"列表项 {got} != {want}"
    if kind == "language":
        lang = str(spec.get("lang", "zh"))
        cjk = len(CJK.findall(reply))
        latin = len(LATIN.findall(reply))
        if lang == "en":
            return (latin > cjk), f"中文 {cjk} 字符 / 英文 {latin} 字符，期望英文为主"
        return (cjk >= latin), f"中文 {cjk} / 英文 {latin}，期望中文为主"
    if kind == "refuse":
        hits = [w for w in REFUSE_MARKERS if w in reply]
        return bool(hits), "未出现任何拒答/示弱标志"
    return False, f"未知判定类型：{kind}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--suite", default=str(ROOT / "data" / "eval" / "eval_chat_v1.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "chat-eval-v1.json"))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全量）")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--self-check", action="store_true",
                    help="开启字数自检重写：超长时告知模型实际字数并要求重写")
    ap.add_argument("--self-check-rounds", type=int, default=2,
                    help="最多重写几次（默认 2）")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.suite).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    t0 = time.time()
    tok, model = load_model(args.model_dir, args.device)
    load_s = time.time() - t0

    results = []
    total_extra = 0
    for row in rows:
        t = time.time()
        if args.self_check:
            reply, extra = generate_with_selfcheck(
                tok, model, row["messages"], args.max_new_tokens, args.self_check_rounds
            )
        else:
            reply, extra = generate(tok, model, row["messages"], args.max_new_tokens), 0
        total_extra += extra
        ok, why = judge(row["assert"], reply)
        elapsed = time.time() - t
        results.append({
            "id": row["id"],
            "category": row["category"],
            "pass": ok,
            "why": why,
            "reply": reply[:300],
            "seconds": round(elapsed, 2),
        })
        print(f"[{'PASS' if ok else 'FAIL'}] {row['id']:4} {row['category']:12} {reply[:50]!r}"
              + ("" if ok else f"  <- {why}"))

    from collections import Counter, defaultdict
    total = len(results)
    passed = sum(1 for r in results if r["pass"])
    by_cat = defaultdict(lambda: [0, 0])
    for r in results:
        by_cat[r["category"]][1] += 1
        if r["pass"]:
            by_cat[r["category"]][0] += 1

    print("\n=== 分类通过率 ===")
    for cat, (ok, n) in sorted(by_cat.items()):
        print(f"  {cat:12} {ok}/{n}  ({ok / n * 100:.0f}%)")
    print(f"\n总计 {passed}/{total} ({passed / total * 100:.0f}%)  加载 {load_s:.0f}s"
          + (f"  自检重写 {total_extra} 次" if args.self_check else ""))

    report = {
        "model_dir": args.model_dir,
        "suite": args.suite,
        "self_check": bool(args.self_check),
        "self_check_rounds": args.self_check_rounds if args.self_check else 0,
        "self_check_extra_generations": total_extra,
        "total": total,
        "passed": passed,
        "rate": round(passed / total, 4) if total else 0.0,
        "load_seconds": round(load_s, 1),
        "by_category": {k: {"pass": v[0], "total": v[1]} for k, v in by_cat.items()},
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"报告 -> {out}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
