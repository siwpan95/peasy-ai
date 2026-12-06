# AI 能力缺口改造落地记录（阶段 0–2，2026-12-06）

> 承接本仓 `docs/AI能力缺口评估与改造路线.md`（原报告，已归档）。
> 本轮落地其 **阶段 0–2** 的代码与工具链；**人工标注 300 条 / 100 偏好对不是代码能替代的**，
> 未完成前任何 AUC / κ / pass^3 判据均不成立（见 §未完成）。

## 阶段 0：评测诚实化（已完成工具面）

- ai-dacao `tools/freeze_eval.py`：从 `gold-graded.jsonl` 冻结 `eval/eval_frozen_v1.jsonl`——
  只收 `source=handwritten` + `grade=recomputable`，与同源 `gold.v3` 做精确 + 8-gram 重叠剔除；
  每条补 lineage `{sha256, seed_id, gen_model, gen_version, filter_verdicts, split}`。
  本次实测：**保留 16 条 / 剔除 16 条**（全部 not_handwritten）。
- ai-dacao `docs/ANNOTATION-TEMPLATE.md`：300 条标注 + 100 偏好对的作业说明与判据（κ≥0.7、敏感性/特异性≥0.85、误杀率≤5%）。
- peasy-ai `evaluation/judge.py` 新增 `CalibratedJudge`：包装任意 Judge，
  输出敏感性/特异性 + Wilson 95%CI + Rogan-Gladen 校正 + Cohen's κ + 误杀率；
  **n<300 时 `passed` 恒 false**（防小样本假通过）。

## 阶段 1：真 LLM 接主链路（已完成，默认关闭）

- peasy-ai `ai/llm_responder.py`：`LLMBackedResponder` + `build_responder`——
  按 `features.llm` 装配，失败抛 `LLMUnavailable`，由 AICore 回落规则链并标 `degraded=true`。
- `ai/core.py`：`respond()` 与 `respond_with_detail()` 前段接 LLM，历史以 Session Turn(user_input/bot_reply) 传入；
  **默认 `features.llm=false`，1.x 行为零变化**（537 passed 实证）。
- `models/router.py`：provider 配置补 `model_dir` 的 `${env:...}` 解析（之前 hf_local 无法用环境变量配路径，真 bug）。
- `config/llm-primary.example.json`：本机 hf_local 4B 为默认生成通道（Qwen3-4B-Instruct-2507），
  hf-embed / hf-rerank 两个 provider 分开配，`quality_first` + `Budget` + `CircuitBreaker` + `local-tiny` 回落。
  实测 `features.llm=true` 且三个 hf provider `available=True`（env 指向本地快照时）。
- 专项测试 `tests/test_llm_responder.py`（6 passed）：启用/降级/历史传递/source=llm。

## 阶段 2：Agent 闭环（已完成 planner 面）

- peasy-ai `orchestration/model_planner.py`：`ModelPlanner`——
  `ModelRouter.chat(tools=schema)` → `tool_calls` 转现有 Action → observation 以 `role=tool` 回灌模型；
  复用 Agent 状态图与检查点（未重写）；最大轮次 8 + router 熔断；未授权工具不暴露 schema。
- 专项测试 `tests/test_model_planner.py`（4 passed）：tool_call 往返 / 观察回灌 / 最大轮次 / 失败降级。
- 注意：`Agent(planner=...)` 构造参数本来就支持注入，本轮不改 agents.py；
  20 个多步任务 pass^3 ≥ 80% 的基准测试待人工构造（见未完成）。

## 验证

- peasy-ai 全量 **537 passed / 2 skipped / 5 subtests**（阶段 0 前 527，新增 10 个专项）。
- ai-dacao 全量 **6 passed**（tools 测试，无回归）。
- 本机环境：`G:\Python314`（3.14.7 / torch 2.13+cu126 / transformers 5.15.1 / RTX 3060 12GB）。

## 未完成（如实记账，非代码可替代）

| 项 | 判据 | 谁做 |
|---|---|---|
| 300 条非同源人工标注 + 100 偏好对 | κ≥0.7；judge 敏感性/特异性≥0.85；误杀率≤5% | 人工标注者（模板已备） |
| `eval_frozen_v1` 从 16 条扩到 300 条 | 重跑 freeze_eval + 校准报告 | 标注完成后自动 |
| 20 个多步任务 + BFCL 50 条 tool_call 用例 | pass^3≥80%；失败重试≥90% | 需构造基准集 |
| 50 条未见指令 LLM vs 规则对照 | LLM≥80% 且规则≤30% | 需人工抽检 |
| A3 CMTEB 外部裁判 / C3 常驻基线 | 与官方分数 ±2% | 方案计划书已记 |

> 阶段 1 结束只可宣称「口径 A 第 1–2 项具备实现」，不得整体宣称「已是 AI」——
> 默认关闭 + 未完成金标意味着这些能力尚未成为可证伪的默认值。

---
*落地：WorkBuddy 会话 2026-12-06-10-17-28；判据以本报告与归档原报告为准。*
