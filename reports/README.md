# reports/ —— 运行记录留档

> **仅供参考**：本目录两份 JSON 是历史运行的原始记录，**不是当前环境的可复现基线**。

| 文件 | 内容 |
|---|---|
| `chat-sessions.json` | 多轮会话记录：`model_dir`（被评模型目录）、`sessions`（逐会话明细）、`system`（系统提示词快照） |
| `roundtrip-report.json` | 往返一致性评测：`suite`（题集，仓内相对 `data/eval/eval_chat_v2.jsonl`）、`total` / `passed`、`results`（逐题） |

## 路径口径

- `model_dir` 原为 `G:/_models/merged/<模型>`，已按铁律 5 **去符盘**为 `/_models/merged/<模型>`。
- `suite` 使用仓内相对路径；若模型目录本身已不存在，数值仍具参考意义，但不可直接复跑。
- 每份 JSON 顶层带 `_disclaimer` 字段，与本文件同义。

## 性质说明

这两份属运行产物（可由评测脚本重跑生成），2026-12-08 按「留档参考」入库；若要作为回归基线，需重新跑一遍并固定 `suite` 与模型版本。
