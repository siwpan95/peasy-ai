#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""chat template round-trip 检查（口径 1 判据②）。

验证三件事：
  1. 结构完整：每条消息都被 <|im_start|>role ... <|im_end|> 正确包裹，
     且 role 顺序与输入一致；
  2. 内容保真：每条消息的正文在渲染结果里逐字出现（不被转义/截断/丢字）；
  3. 无控制符泄漏：消息正文里若出现模板控制符，说明存在注入风险，
     或者上游数据被污染。

不加载模型权重，只加载 tokenizer（几十 MB），可在 CI 里跑。

用法：
    python tools/check_chat_roundtrip.py --model-dir G:/_models/merged/sft-system-v2 \
        --suite data/eval/eval_chat_v1.jsonl --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Qwen3 / ChatML 的控制符。换模型家族时这里要跟着改。
CONTROL_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|end|>")


def load_tokenizer(model_dir: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def check_one(tok, row: dict) -> dict:
    """检查单条用例，返回 {id, ok, problems}。"""
    messages = row["messages"]
    problems: list[str] = []

    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # 1 结构：头尾与 role 序列
    if not rendered.startswith("<|im_start|>"):
        problems.append("渲染结果未以 <|im_start|> 开头")
    if not rendered.rstrip().endswith("<|im_start|>assistant"):
        problems.append("渲染结果未以生成提示 <|im_start|>assistant 结尾")

    for msg in messages:
        expected = f"<|im_start|>{msg['role']}"
        if expected not in rendered:
            problems.append(f"缺少角色标记：{expected}")

    # 2 内容保真：正文逐字出现（去空白比较，避免模板插入换行导致误判）
    normalized = rendered.replace("\r\n", "\n")
    for idx, msg in enumerate(messages):
        body = msg["content"].strip()
        if not body:
            problems.append(f"第 {idx} 条消息内容为空")
            continue
        if body not in normalized:
            problems.append(f"第 {idx} 条（{msg['role']}）正文未在渲染结果中出现")

    # 3 控制符泄漏：正文里出现模板控制符 = 注入风险
    for idx, msg in enumerate(messages):
        for token in CONTROL_TOKENS:
            if token in msg["content"]:
                problems.append(f"第 {idx} 条（{msg['role']}）正文含控制符 {token}")

    # 4 token 化再解码应保持稳定（防 tokenizer 边界破坏）
    ids = tok(rendered, add_special_tokens=False)["input_ids"]
    back = tok.decode(ids, skip_special_tokens=False)
    for msg in messages:
        body = msg["content"].strip()
        if body and body not in back:
            problems.append(f"round-trip 后正文丢失：{body[:20]}…")

    return {"id": row.get("id", "?"), "ok": not problems, "problems": problems,
            "tokens": len(ids), "chars": len(rendered)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--suite", default=str(ROOT / "data" / "eval" / "eval_chat_v1.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "roundtrip-report.json"))
    ap.add_argument("--json", action="store_true", help="只输出 JSON 摘要")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.suite).read_text(encoding="utf-8").splitlines() if line.strip()]
    tok = load_tokenizer(args.model_dir)

    results = [check_one(tok, row) for row in rows]
    passed = sum(1 for r in results if r["ok"])

    if not args.json:
        for r in results:
            mark = "PASS" if r["ok"] else "FAIL"
            print(f"[{mark}] {r['id']:5} {r['tokens']:4} tok  {r['chars']:5} chars")
            for p in r["problems"]:
                print(f"        - {p}")

    print(f"\nround-trip {passed}/{len(results)} 通过")
    report = {
        "model_dir": args.model_dir,
        "suite": args.suite,
        "total": len(results),
        "passed": passed,
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if not args.json:
        print(f"报告 -> {out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
