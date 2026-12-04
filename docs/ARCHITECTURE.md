# peasy-ai 架构（P0–P8）

> 本文件是 `PLAN.md` 的工程落地说明，随阶段更新。
> 当前状态：**P0 – P8 完成**——12 层包、12 个 Protocol、9 类注册表、配置 v2、CLI 骨架、
> 模型层（4 个 provider + 路由）、记忆层（五层 + JSON/SQLite）、知识层（BM25 + FTS5 + 引用）、
> 行动层（工具 / 权限 / 沙箱 / 审批 / MCP）、编排层（图 / 检查点 / 副作用台账 / Agent / 多智能体 / A2A）、
> 安全层（输入 / 输出 / 策略 / 污点 / 审计链）、评测层（指标 / judge / 门禁 / 回放）、
> 可观测（span / 导出 / 脱敏 / 体检）、接口层（HTTP + OpenAI 兼容 + SSE 续传）；
> 所有新能力默认关闭，旧 127 项测试与 `selfcheck.py` 保持全绿。

## 1. 分层

| 层 | 包 | 职责 | P0 状态 |
|---|---|---|---|
| L0 | `kernel/` | 契约、注册表、容器、事件、配置、开关、错误、生命周期、版本 | ✅ |
| L1 | `models/` | provider、路由、结构化输出、工具调用、计量 | ✅ 4 provider + 路由 |
| L2 | `nlu/` | 归一化、意图、槽位、改写、校准 | 协议 + 最小实现 |
| L3 | `knowledge/` | 摄取、切块、BM25、向量、融合、重排、引用 | ✅ BM25 + SQLite FTS5 |
| L4 | `memory/` | 工作 / 会话 / 情景 / 语义 / 程序 / 画像 | ✅ 五层 + JSON/SQLite |
| L5 | `reasoning/` | 规划、校验、分解、预算、反思 | 单步规划器 |
| L6 | `actions/` | 工具、权限、沙箱、审批、MCP、A2A、技能 | ✅ 5 内置工具 + 权限/审批/MCP |
| L7 | `orchestration/` | 图、检查点、运行时、Agent、多智能体、调度 | ✅ 图 + 检查点 + Agent |
| L8 | `guardrails/` | 输入 / 输出 / 策略 / 污点 / 审计 | ✅ 规则版 + 审计链 |
| L9 | `evaluation/` | 数据集、指标、judge、harness、报告、回放 | ✅ 指标 + 三道门禁 |
| L10 | `telemetry/` | span、trace、metrics、脱敏、诊断 | ✅ span + jsonl + 体检 |
| L11 | `interfaces/` | CLI / HTTP / OpenAI 兼容 / Web UI | ✅ CLI + HTTP + 调试面板 |
| — | `packs/` | 领域包清单与加载器 | 清单 + 加载器 |
| — | `compat/` | 旧路径别名与弃用告警 | 机制 |

依赖方向只向下。跨层调用通过 `Context` 的注册表与事件总线，不 import 具体实现。

## 2. 一次请求（目标形态）

```
接口 → 输入护栏 → 路由 ─┬─ 快速路径（缓存/记忆/规则/小模型）
                        ├─ RAG（检索→融合→重排→引用）
                        └─ Agent（计划→行动→观察→反思）
                              ↓
                        上下文构建（预算/压缩/分区）
                              ↓
                        模型 provider（本地/远程/流式）
                              ↓
                        输出护栏 → 记忆写入 → 响应
```

P0 尚未接线路由；旧路径仍走 `ResponsePipeline` 的 6 阶段。

## 3. 扩展点

| 想扩展 | 注册位置 | 实现协议 |
|---|---|---|
| 模型 | `context.register("models", name, factory)` | `ModelProvider` |
| 工具 | `context.register("tools", name, factory)` | `Tool` |
| 记忆后端 | `context.register("memory", name, factory)` | `MemoryStore` |
| 检索 / 索引 | `context.register("retrievers"/"index", ...)` | `Retriever` / `IndexBackend` |
| 护栏 | `context.register("guards", ...)` | `Guard` |
| 规划器 | `context.register("planners", ...)` | `Planner` |
| 检查点 | `context.register("stores", ...)` | `CheckpointStore` |
| 导出器 | `context.register("exporters", ...)` | `TraceExporter` |
| 领域包 | `easy_ai.packs.PackManifest` | `Pack` |

第三方入口约定：`easy_ai.plugins` entry point，指向 `register(registry)`。

## 4. 配置优先级

```
代码默认值 → ~/.peasy/config.json → 项目 peasy.config.json
          → config/profiles/<name>.json → PEASY__A__B 环境变量 → CLI 参数
```

- 未知键告警、类型错误报路径；
- `${env:NAME}` / `${file:path}` / `${secret:NAME}` 只在用点解析，不落日志；
- v1 配置自动迁移，旧键（`rules` / `safety` / `matchers`）原样保留。

## 5. 默认关闭矩阵（P0）

所有 `features.*` 均为 `false`。不配置任何新段时：
`AICore()` 仍走规则 / 记忆 / 马尔科夫 / TextCNN，`respond()` 行为与 1.1.0 一致。

打开某个能力的最小步骤：

```bash
peasy-ai init                 # 生成 peasy.config.json
peasy-ai config explain features.rag
# 编辑 features.rag=true，并配置 knowledge.sources
peasy-ai config validate
```

## 6. 性能基线

| 指标 | 1.1.0 | P4 | 预算 |
|---|---:|---:|---:|
| `import easy_ai` | 191 ms | ~6 ms | ≤80 ms |
| `AICore()` | — | 0.7 ms | ≤150 ms |
| BM25 top-5（10k chunk） | — | 18.7 ms p95 | ≤50 ms |
| 工具调用开销（本地工具） | — | <1 ms | ≤5 ms |
| MCP 一次往返（本地 stdio） | — | 约 0.2 s 启动 + 单次往返毫秒级 | — |
| 测试 | 127 | 479 | 只增不减 |

## 7. 下一步

- P9 剩余：六篇 guide、API reference、性能基线、extras 组合验收（插件发现已落地 1.12.0）；
- 领域包数据契约（角色卡/模组/存档迁移）。

阶段门与验收见 `PLAN.md` §16。

## 8. 行动层的执行链

```
tool.call(name, args)
  ├─ 开关：tools.enabled / features.tools（关 → FeatureDisabled）
  ├─ 查表：ToolRegistry（无 → ToolError）
  ├─ 校验：validate_args(spec.parameters)（不合 → ToolError）
  ├─ 权限：PermissionEngine
  │    ├─ deny（风险/名字/白名单/路径越界/域名不在白名单）→ PolicyDenied
  │    └─ ask（风险 ≥ approval.min_risk）→ 需 ApprovalManager.consume(token)
  ├─ 执行：线程 + 超时；工具异常 → ToolResult(ok=False)
  └─ 落账：审计 JSONL（工具名 + 参数摘要 + 决策 + 耗时），事件 tool.called
```

MCP 服务端的 `tools/call` 直接复用同一条链，不存在绕过权限的旁路。

## 9. 编排层的恢复语义

```
run(thread_id)
  ├─ 每步成功 → 写检查点（state + history + next_node）
  ├─ 有副作用节点：先 effect_intent，再执行，最后 effect_done
  └─ 异常 / 超预算 / interrupt_before → 状态置 failed / interrupted 并落盘

resume(thread_id)
  ├─ 读检查点 → 从 next_node 继续，已完成步骤不重跑
  └─ 若某副作用只有 intent 没有 done → 跳过并记入 skipped_effects（至多一次）
```

代价：至多一次意味着极端情况下可能少做一次副作用；要恰好一次，需要副作用方
支持以 `node#step` 为幂等键去重。这个边界写在 `orchestration/checkpoint.py` 里。

## 10. 质量契约（跨仓边界）

```
调用方（ai-dacao / CLI / 未来 HTTP）
  ├─ 进程内：easy_ai.quality.QualityService      ← 热路径，无 IPC
  └─ 跨进程：open_client(transport="stdio")      ← JSON-RPC 2.0，一行一条
                    ↓ 同一套方法表 peasy.quality.v1
             classify / route / review / select / train / manifest
```

三条不变量：结果可复现（跨进程逐字段相等）、响应结构受 `validate_response` 约束、
异常类型在两种 transport 下一致。详见 `docs/CONTRACT-quality.md`。

## 11. 接口层的请求链

```
POST /v1/chat/completions
  ├─ Router.match（404 / 405）
  ├─ App：鉴权（Bearer）→ 体积上限（413）
  ├─ to_chat_request：OpenAI 形状 → ChatRequest（400）
  ├─ GuardChain.check_input（注入 → 403 POLICY_DENIED）
  ├─ ModelRouter.chat / stream
  ├─ GuardChain.check_output（PII → 脱敏）
  └─ to_openai_response / SSE chunk
```

流式请求的生成在独立线程，事件进 `StreamStore`（TTL 120s、容量上限）；
连接只是读者，断开不中断生成，`/v1/streams/{id}` + `Last-Event-ID` 续传。

## 12. 领域包与别名

```
easy_ai/packs/
  manifest.py   peasy.pack/v1（name/version/kind/entry/capabilities/requires）
  loader.py     登记 → import entry → setup(loader)；allow/deny、版本冲突
  quality/      分类器、校准、模型注册、规则门 + review()
  narrative/    原 engine/（场景推进、条件求值）
  trpg/         原 trpg/ + paotuan/（跑团子应用）
```

旧路径（`easy_ai.ai.*` / `engine.*` / `trpg.*` / `paotuan.*`）**保留别名模块**：
从新模块复制同一批对象，因此 `is` 判断成立，1.x 的 pickle 也能按旧路径解析。
别名至少保留到 2.0。
