# peasy-ai 框架全面拓展计划书

> **状态**：P0 – P8 已完成（1.2.0 – 1.11.0）；P9 第一批（插件发现/信任/示例/指南）已完成（1.12.0）；
> P9 剩余：六篇 guide、API reference、性能基线、extras 组合验收、2.0.0
> **版本**：v2.1 ／ 2026-12-04
> **目标版本**：2.0.0（P0–P4 先走 1.x 增量，P5 起进 2.0 beta）
> **落地点**：本地仓 `peasy-ai`（Gitee `siwpan98/peasy-ai`）
> **一句话**：把「配置驱动的对话核心」升级为「本地优先、零硬依赖、协议兼容的 AI 运行时」——
> 内核 + 能力插件 + 领域包，所有新能力默认关闭，骨架先立起来。

---

## 0. 阅读指南

| 章节 | 回答什么问题 |
|---|---|
| 1 | 一页看完：现状 → 目标、三条主线、五个不变 |
| 2 | 现状盘点：代码事实、已有能力、结构性缺口 |
| 3–4 | 目标、非目标、设计原则与硬约束 |
| 5–6 | 目标架构、目录树、内核契约 |
| 7–11 | 各能力层的具体设计（接口 / 模块 / 开关 / 验收） |
| 12–13 | 协议适配、插件与领域包 |
| 14 | 配置体系与默认关闭矩阵 |
| 15 | 兼容与迁移 |
| 16 | 分阶段路线图 |
| 17–19 | 测试、安全、风险 |
| 20–22 | 待拍板、借鉴记账、验收清单 |
| 附录 | CLI / HTTP / 术语 / 参考 |

标记约定：✅ 已存在 ｜ 🔁 迁移改造 ｜ 🆕 新增 ｜ ⏸ 默认关闭 ｜ 🧪 仅测试夹具

---

## 1. 结论摘要

### 1.1 一句话判断

现有代码是一个**打磨得不错的单进程规则对话器**（13k 行、零依赖、127 测试全绿），
但它没有「模型、知识、工具、编排、协议、评测、可观测」这七层的位置。
继续在 6 阶段管道上叠功能，会变成条件分支爆炸；正确的做法是**先换骨架，再填能力**。

### 1.2 现状 → 目标（能力矩阵）

| 能力 | 1.1.0 现状 | 2.0 目标 |
|---|---|---|
| 对话 | 规则 / 记忆 / 马尔科夫 / TextCNN 竞争 | 混合路由：缓存→记忆→规则→小模型→RAG→Agent，按成本与置信度选路 |
| 模型 | 无 provider 概念 | 7 类 provider（mock / OpenAI 兼容 / Ollama / llama.cpp / ONNX / HF / 本地小模型）+ 路由 + 熔断 + 预算 |
| 记忆 | 键值记忆 + 会话列表 | 工作 / 情景 / 语义 / 程序 / 画像 五层 + 巩固 + 遗忘 + 时序事实 |
| 知识 | 无文档索引 | 摄取→切块→BM25+向量→融合→重排→引用 + 可选图谱 |
| 工具 | 无 | Tool 协议 + 能力权限 + 沙箱 + 人工审批 + MCP 客户端/服务端 |
| 编排 | `pipeline.py` 硬编码 6 阶段 | 状态图 + 检查点 + 中断恢复 + 单/多智能体 + A2A |
| 协议 | 无 | MCP 2026-07-28、A2A v1.0.1、OpenAI Chat Completions、OTel GenAI、Agent Skills |
| 安全 | 关键词子串匹配 | 五层防线 + 策略 DSL + 污点标记 + 审计链 + PII 脱敏 |
| 评测 | `tools/eval_*.py` 脚本 | 数据集 + 指标 + LLM judge + 回归门 + 报告 + 轨迹回放 |
| 可观测 | `logging` | span/trace/metrics，OTel GenAI 字段，默认只落本地 JSONL |
| 服务化 | CLI + tkinter | CLI / TUI / HTTP+SSE / WebSocket / OpenAI 兼容 / Web UI |
| 扩展 | 装饰器注册匹配器 | entry points + 本地插件目录 + 领域包 + 签名校验 |
| 硬依赖 | 0 | **仍然是 0**（不变） |

### 1.3 三条主线

1. **内核插件化**：一切能力都走 `Protocol + Registry + 配置开关`。
   没装依赖、没开开关时，注册的是 `Null*` 实现——框架结构在，行为不变。
2. **协议标准化**：MCP 管工具、A2A 管智能体、OpenAI 格式管模型入口、
   OTel GenAI 管可观测、SKILL.md 管技能包。不自造协议，只做适配层。
3. **混合智能**：不假定「一定要用大模型」。规则、检索、线性模型、TextCNN、
   本地 LLM、远程 LLM 都是可选路径，由路由器按置信度、成本、延迟、可用性择优。

### 1.4 五个不变

| 不变项 | 含义 |
|---|---|
| 核心零硬依赖 | `pip install peasy-ai` 不拉任何第三方包，`import easy_ai` 可跑 |
| 配置驱动 | 新能力全部由 JSON 配置声明，代码里不写死策略 |
| MIT 公开 | 沿用铁律 0，不转私有、不改许可 |
| 向后兼容 | `AICore` / `create()` / `ResponsePipeline` / `engine` / `trpg` 全部可用 |
| 中文优先 | 文档、错误信息、示例默认中文；英文只用于代码标识符 |

### 1.5 交付策略：骨架先行

P0 一次性把**全部 12 层的包、Protocol、注册表、配置段、CLI 命令、测试夹具**建出来，
实现可以是 no-op / 内存版。之后每个阶段只做「把某个 Null 实现换成真实现」，
**不改接口、不改调用方**。这正对应「哪怕默认不启用，也先把框架构建出来」。

### 1.6 外部调研结论（2026-12）

调研范围：Agent 框架格局、MCP/A2A/Skills 协议、记忆与 RAG 实践、评测与护栏、可观测。
调研时间 2026-12-04；优先采信官方规范与项目文档，工程博客只作旁证。完整来源见附录 D。

| 结论 | 信号 | 对设计的影响 |
|---|---|---|
| 没有框架在所有维度赢 | LangGraph 赢编排、CrewAI 赢上手、官方 SDK 赢模型绑定 | 不自称全能；做内核 + 适配器，允许替换 |
| 记忆是普遍短板 | 主流框架都缺生产级长程记忆与自动整理 | 五层记忆 + 巩固 + 时序事实，独立成层，默认关 |
| 上下文工程要自己做 | 预算、压缩、缓存，框架只给循环 | `WorkingMemory + ContextBuilder` 作为一等公民 |
| MCP 已转无状态 | 2026-07-28：discover、MRTR、Tasks、Skills、subscriptions | 适配层按新规范，保留旧版兼容模式 |
| A2A 已冻结 v1.0 | AgentCard + Task 四对象，AAIF 治理 | 只做卡片与任务，不自造协议 |
| OTel GenAI 字段趋稳 | 核心 token 字段稳定，agent/tool span 仍标实验 | 采用字段 + 独立映射层，规范变动只改映射 |
| RAG 共识是最小架构 | 混合检索 + 重排 + 上下文前缀收益最高；GraphRAG 只治多跳 | 按症状选组件，默认 BM25，向量/图谱逐级开 |
| Agent 评测要看轨迹 | 结果 + 轨迹、pass^k、成本、基准污染 | harness 内置轨迹指标与多次重复 |
| 单层护栏不够 | 分层可把 ASR 从 73% 降到 8.7%，自适应攻击仍 >85% | 五层防线 + 默认拒绝 + 不承诺绝对安全 |
| Skills 成为开放格式 | SKILL.md 渐进披露，按需加载 | 原生技能加载，token 占用可控 |

---

## 2. 现状盘点（事实，不是需求）

### 2.1 代码规模

| 项 | 数值 | 备注 |
|---|---|---|
| Python 文件 | 69 | `src/easy_ai/**` |
| 源码行数 | 13,065 | 不含 `build/`、`dist/` |
| 测试 | 127 用例 / 1,434 行 | 8 个测试文件 |
| 文档 | 8 篇基线文档 | `docs/BASELINE_*.md`、`DEEPEN_P0.md`、`E2E_NEURAL.md` |
| 发行版 | 1.1.0 | `pyproject.toml` |
| `import easy_ai` | **191 ms**（实测） | `python -X importtime` |
| 硬依赖 | 0 | 可选 `numpy` / `jieba` / `scikit-learn` |

子包规模：

| 子包 | 行数 | 职责 |
|---|---:|---|
| `ai/` | 5,979 | AICore、管道、匹配器、记忆、会话、意图、评估、TextCNN |
| `paotuan/` | 3,752 | 「迷失之镜」跑团子应用（战斗、环境、物品、存档、视图） |
| `trpg/` | 1,262 | 骰子、随机表、训练器、适配器、GUI |
| `engine/` | 845 | 叙事引擎（场景、条件、选项、存读档、撤销重做） |
| 根 | 804 | `main.py` CLI、包导出 |
| `ui/` | 423 | tkinter 聊天窗口 |

### 2.2 已有能力（值得保留的资产）

| 资产 | 位置 | 价值 |
|---|---|---|
| 置信度竞争 | `ai/pipeline.py::_competitive_match` | 多匹配器并行、按置信度选优，不是首命中 |
| 匹配器注册表 | `ai/matchers/registry.py` | 装饰器注册 + 自动发现，已有 ComfyUI 式插件雏形 |
| 配置驱动 | `ai/config_loader.py` | 规则/安全词/回复模板全在 JSON |
| 可控降级 | `pipeline._init_matchers` | 可选依赖缺失时跳过匹配器，不拖垮启动 |
| 记忆持久化 | `ai/memory.py` | 记忆 + 会话 + 元数据，线程安全、原子写 |
| 叙事引擎 | `engine/core.py` | 场景图、条件、属性效果、存档、撤销/重做 |
| TRPG 工具 | `trpg/tools.py` | 骰子表达式、随机表、NPC/任务/战利品 |
| 训练场闭环 | `trpg/trainer.py` + `paotuan/` | 跑团事件 → 知识条目，真实语料来源 |
| 小模型链路 | `textcnn.py` / `neural.py` / `features.py` / `linear.py` | 纯 numpy 的 CNN / 特征 / 线性分类器 |
| 校准与判定 | `calibration.py` / `decision.py` / `rules.py` | temperature scaling、ECE、统一 accept/audit/negative |
| 模型注册 | `model_store.py` | 版本、sha256、基线比较、回滚 |
| 离线基线 | `tools/eval_*.py` + `docs/BASELINE_*.md` | 可复现的评估方法与诚实负面结论 |

### 2.3 结构性缺口（14 项）

| # | 缺口 | 证据 | 影响 |
|---|---|---|---|
| G1 | 流程硬编码 | `pipeline.py` 固定 6 阶段，`process()` 顺序写死 | 无法插入条件分支、循环、重试、恢复 |
| G2 | 无模型层 | 没有 provider / token 计量 / 流式 / 重试 | 接任何 LLM 都要改核心 |
| G3 | 记忆扁平 | `MemoryStore` 是 `问题 → 答案列表` + 会话 | 无时间、事实、置信度、巩固、遗忘 |
| G4 | 无知识层 | 语料只服务训练与检索匹配 | 无文档索引、无引用、无 RAG |
| G5 | 无工具层 | 没有 Tool 协议、权限、沙箱 | 不能安全地让模型动手 |
| G6 | 无编排层 | 无图、无检查点、无中断 | 长任务一断即废，多智能体无从谈起 |
| G7 | 无协议适配 | 无 MCP / A2A / OpenAI 兼容 | 无法接入 2026 年的工具与智能体生态 |
| G8 | 安全单薄 | `_check_safety` 只做关键词 `in` 判断 | 挡不住注入、间接注入、输出泄露 |
| G9 | 评测脚本化 | `tools/eval_*.py` 各自为战 | 无统一数据集、无回归门、无 judge 校准 |
| G10 | 无可观测 | 只有 `logging` | 无 trace、无 span、无成本/延迟归因 |
| G11 | 无服务化 | 只有 CLI / tkinter | 不能被别的进程、语言、前端调用 |
| G12 | 配置单层 | 单个 JSON，`SCHEMA_MIGRATIONS` 是空表 | 无分层、无校验、无密钥引用、无迁移 |
| G13 | 扩展面窄 | 只能注册匹配器/响应器 | 不能扩展 provider、store、guard、pack |
| G14 | 版本漂移 | `__init__.__version__ = 1.0.1`，`pyproject = 1.1.0` | 发布与运行时自述不一致 |

另有已知 UI 问题（tkinter `place()` 绝对定位、单主题），归入 P8 的可选改造，不阻塞主线。

### 2.4 为什么现在必须换骨架

1. **功能压力已经出现**：1.1.0 新增了特征层、校准、线性模型、模型注册、规则路由，
   这些都属于「判定/训练」，却被塞进 `ai/` 平铺目录——因为没有更合适的层。
2. **协议面在 2026 年定型**：MCP 2026-07-28 转为无状态、引入 `server/discover`、
   MRTR、Tasks、Skills；A2A 到 v1.0.1；OTel GenAI 字段稳定。现在做适配，成本最低。
3. **继续加分支的边际成本在上升**：每加一种能力（LLM、RAG、工具）都要在
   `process()` 里插一段 `if`，测试组合爆炸，回归风险高于重写骨架。
4. **现有资产可以整体搬走**：匹配器、记忆、叙事、TRPG、判定器都是「叶子」，
   换骨架不需要重写它们，只需要重新挂载。

---

## 3. 目标与非目标

### 3.1 定位

> **peasy-ai = 本地优先的 AI 运行时。**
> 一个可嵌入任意 Python 项目的内核：模型、记忆、知识、工具、编排、评测、可观测
> 都是可替换插件；默认零依赖、默认离线、默认关闭一切新能力。

三类使用者：

| 使用者 | 入口 | 得到什么 |
|---|---|---|
| 应用开发者 | `import easy_ai` | 五行代码拿到一个可配置的对话/Agent 运行时 |
| 终端用户 | `peasy-ai` CLI | 聊天、故事、跑团、索引、评测、诊断 |
| 扩展作者 | 插件 / 领域包 | 不改核心就能加 provider、工具、记忆后端、领域能力 |

### 3.2 目标（可验收）

| # | 目标 | 验收口径 |
|---|---|---|
| T1 | 骨架完整 | 12 层包、12 个 Protocol、9 类注册表在 P0 全部存在 |
| T2 | 默认不变 | 不配置任何新段时，127 项旧测试 + selfcheck 全绿，行为逐字节一致 |
| T3 | 零硬依赖 | 干净 venv 只装本包，`import` + `AICore()` + `respond()` 可用 |
| T4 | 模型可插 | 同一段对话代码，切换 mock / OpenAI 兼容 / Ollama 不改调用方 |
| T5 | 知识可查 | 10k chunk 语料，BM25 top-5 延迟 p95 ≤ 50ms，带引用 |
| T6 | 记忆可分层 | 情景/语义分开存储，事实带有效期与来源，可导出/删除 |
| T7 | 工具可控 | 未授权工具默认拒绝；写/执行类必须审批；越界路径 100% 拦截 |
| T8 | 编排可恢复 | 图执行到第 N 步崩溃，`--resume` 从检查点继续，不重复副作用 |
| T9 | 协议可用 | MCP 客户端通过录制夹具一致性测试；A2A Agent Card 可被发现 |
| T10 | 评测有门 | 一条命令跑金标集，输出报告并按阈值卡住回归 |
| T11 | 可观测 | 每次模型/工具/检索调用都有 span，字段符合 OTel GenAI |
| T12 | 启动预算 | `import easy_ai` ≤ 80ms，`AICore()` ≤ 150ms（无可选依赖） |

### 3.3 非目标（明确不做）

| 不做 | 理由 | 留给谁 |
|---|---|---|
| 训练/微调大模型 | 本机算力与职责都不匹配 | 外部训练栈；本仓只保留小模型训练 |
| 多租户 SaaS 控制台 | 不是框架职责 | 上层产品 |
| 自研向量数据库 | 工程量大、生态已成熟 | 适配 FAISS/Chroma/Qdrant/pgvector |
| 自研前端框架 | 单页无构建即可 | 可选 Web UI |
| 重写 tkinter UI | 投入产出比低 | P8 可选主题/布局改造 |
| 替代 LangGraph/LlamaIndex | 不抢生态位 | 提供可选适配器，不绑死 |
| 内置任何云厂商密钥 | 安全红线 | 用户配置 / 环境变量 |

> 注：以上是**职责边界**，不是「做不到」。凡是属于框架职责的能力，本计划一律先建骨架。

---

## 4. 设计原则与硬约束

| # | 约束 | 具体 enforceable 规则 | 怎么强制 |
|---|---|---|---|
| C1 | 核心零硬依赖 | `dependencies = []` 永不变；新依赖只能进 extras | `tests/no_deps` + CI |
| C2 | 新能力默认关闭 | 所有 `features.*` 默认 `false`；所有新 provider 默认 `enabled: false` | 配置 schema 默认值 + 快照测试 |
| C3 | 缺依赖必须降级 | 插件 import 失败 → 注册 `Null*` / 跳过，不抛到启动路径 | 每个可选后端一个「缺依赖」测试 |
| C4 | 接口先于实现 | 每个能力先有 Protocol 与 no-op 实现，再有真实现 | P0 合同测试 |
| C5 | 不破坏旧 API | `AICore` / `create` / `ResponsePipeline` / `engine` / `trpg` 至少保留一个 minor | API 快照测试 |
| C6 | 配置分层且可解释 | 每个生效值能回答「来自哪个文件/环境变量」 | `peasy-ai config explain` |
| C7 | 无盘符 | 代码/配置/文档不出现 `G:\` 等绝对路径 | `tests/test_no_abs_paths.py` |
| C8 | 中文 Windows 安全 | 所有文本 IO 显式 `encoding="utf-8"`；写文件不带 BOM | lint 规则 + 测试 |
| C9 | 网络默认关 | 无显式配置不发任何出站请求；遥测默认不外传 | 网络桩测试 |
| C10 | 执行默认拒 | 工具未在白名单 → deny；写/执行 → ask/deny | 权限矩阵测试 |
| C11 | 可回滚 | 每阶段一个可独立回退的 PR；检查点/配置/模型均可回滚 | 发布清单 |
| C12 | 文档即测试 | 文档里的代码块进 `tests/docs_examples` 执行 | CI |

---

## 5. 目标架构

### 5.1 分层

```
┌─────────────────────────────────────────────────────────────────────┐
│ L11 接口    CLI · TUI · HTTP/SSE · WS · OpenAI 兼容 · MCP · A2A · Web │
├─────────────────────────────────────────────────────────────────────┤
│ L10 可观测  Span/Trace · Metrics · Redact · Doctor                   │
│ L9  评测    Dataset · Metrics · Judge · Harness · Report · Replay    │
│ L8  安全    Input · Output · Policy DSL · Taint · Audit              │
├─────────────────────────────────────────────────────────────────────┤
│ L7  编排    Graph · Checkpoint · Runtime · Agents · Multi · Scheduler│
│ L6  行动    Tool · Permission · Sandbox · Approval · MCP · A2A·Skill │
│ L5  推理    Planner · Critic · Decompose · Budget · Reflection        │
├─────────────────────────────────────────────────────────────────────┤
│ L4  记忆    Working · Session · Episodic · Semantic · Procedural     │
│ L3  知识    Source · Chunk · BM25 · Vector · Hybrid · Rerank · Cite  │
│ L2  理解    Normalize · Intent · Slots · Keywords · Rewrite · Calib  │
│ L1  模型    Provider · Router · Structured · ToolCall · Usage        │
├─────────────────────────────────────────────────────────────────────┤
│ L0  内核    Contracts · Registry · Context(DI) · Events · Config ·   │
│             Flags · Errors · Lifecycle · Version                     │
├─────────────────────────────────────────────────────────────────────┤
│ 领域包      narrative（叙事） · trpg（跑团） · quality（判定/训练）   │
└─────────────────────────────────────────────────────────────────────┘
```

依赖方向**只向下**：L6 可以调 L1/L2/L4，L1 不知道 L6 存在。
跨层通信走内核的事件总线与注册表，不允许 import 具体实现。

### 5.2 一次请求的数据流

```
用户
 │
 ▼
接口层（CLI / HTTP / WS）
 │
 ▼
┌──────────────┐   超长/编码/注入/策略
│ Input Guards │───────────────► 拒绝（带原因码）
└──────┬───────┘
       ▼
┌──────────────┐   意图 / 复杂度 / 成本 / 可用性
│    Router    │
└──┬────┬────┬─┘
   │    │    └──────────────► Agent Loop（plan → act → observe → reflect）
   │    └───────────────────► RAG（retrieve → fuse → rerank → compose → cite）
   └────────────────────────► Fast Path（cache → memory → rules → tiny model）
                                   │
                                   ▼
                          ┌─────────────────┐
                          │ Context Builder │  预算 / 压缩 / 分区 / 钉住
                          └────────┬────────┘
                                   ▼
                          ┌─────────────────┐
                          │ Model Provider  │  本地 / 远程 / 流式
                          └────────┬────────┘
                                   ▼
                          ┌─────────────────┐
                          │ Output Guards   │  schema / PII / 引用 / 策略
                          └────────┬────────┘
                                   ▼
                          ┌─────────────────┐
                          │ Memory Writer   │  情景 / 事实 / 画像（异步）
                          └────────┬────────┘
                                   ▼
                                响应
```

### 5.3 目标目录树

```
peasy-ai/
├── PLAN.md                         🆕 本计划书
├── README.md                       🔁 重写：定位、能力矩阵、30 行上手
├── pyproject.toml                  🔁 2.0：extras 矩阵、entry points、py≥3.10
├── agent.contract.yml              🔁 保留「判定器与训练」角色声明
├── schema/                         🆕 机器可读契约
│   ├── config.schema.json
│   ├── pack.schema.json
│   ├── tool.schema.json
│   ├── agent.schema.json
│   ├── memory.schema.json
│   └── eval.schema.json
├── src/easy_ai/
│   ├── __init__.py                 🔁 懒加载门面：Runtime/Agent/Graph/tool/skill
│   ├── kernel/                     🆕 9 文件
│   │   ├── contracts.py            Protocol 全集（12 个）
│   │   ├── registry.py             泛型注册表 + entry point 发现
│   │   ├── context.py              服务容器（DI）
│   │   ├── events.py               事件总线
│   │   ├── config.py               分层配置 + 密钥引用 + 迁移
│   │   ├── flags.py                特性开关 + 能力探测
│   │   ├── errors.py               错误分类 + 可重试 + 用户文案
│   │   ├── lifecycle.py            组件状态机 + 拓扑启动 + 回滚
│   │   └── version.py              版本单一来源 + API 版本
│   ├── models/                     🆕
│   │   ├── types.py                Message/ChatRequest/ChatResponse/Usage
│   │   ├── base.py                 ModelProvider 协议 + 能力声明
│   │   ├── router.py               选路 / 回退 / 熔断 / 预算
│   │   ├── structured.py           JSON Schema 约束输出 + 修复环
│   │   ├── toolcall.py             各家 tool_call 归一化
│   │   ├── usage.py                token / 成本计量
│   │   └── providers/              mock · openai_compat · ollama · local_tiny
│   │                               · llamacpp · onnx_genai · hf
│   ├── nlu/                        🔁 现 ai/intent、matchers、features、calibration
│   │   ├── normalize.py intent.py slots.py keywords.py rewrite.py calibrate.py
│   │   ├── matchers/               （从 ai/matchers 平移）
│   │   └── tiny/                   textcnn.py（本地小模型，供 provider 与 quality 复用）
│   ├── knowledge/                  🆕
│   │   ├── source.py chunk.py bm25.py vector.py hybrid.py
│   │   ├── rerank.py query.py citation.py graph.py manifest.py
│   ├── memory/                     🔁 现 ai/memory、session 升级
│   │   ├── types.py working.py session.py episodic.py semantic.py
│   │   ├── procedural.py profile.py consolidate.py privacy.py
│   │   └── stores/                 json_store · sqlite_store · vector_store
│   ├── reasoning/                  🆕 planner · critic · decompose · budget · reflection
│   ├── actions/                    🆕
│   │   ├── tool.py registry.py permissions.py sandbox.py approval.py skills.py
│   │   ├── mcp/                    client · server · transport · codec
│   │   └── a2a/                    card · client · server
│   ├── orchestration/              🆕 graph · checkpoint · runtime · agents
│   │                               · multi · workflow · scheduler
│   ├── guardrails/                 🆕 input · output · policy · taint · audit
│   ├── evaluation/                 🆕 dataset · metrics · judge · harness
│   │                               · report · replay
│   ├── telemetry/                  🆕 span · exporters · metrics · redact · doctor
│   ├── interfaces/                 🆕 cli · http · openai_api · web
│   │   └── tk/                     🔁 现 ui/chat_ui.py
│   ├── packs/                      🆕
│   │   ├── manifest.py loader.py
│   │   ├── narrative/              🔁 现 engine/
│   │   ├── trpg/                   🔁 现 trpg/ + paotuan/
│   │   └── quality/                🔁 现 ai/{decision,calibration,features,linear,
│   │                                    model_store,rules,backend}.py
│   ├── compat/                     🆕 旧路径别名 + 弃用告警
│   ├── ai/                         🔁 保留为兼容层（AICore / pipeline / matchers）
│   ├── engine/ trpg/ paotuan/ ui/  🔁 P8 后仅剩 re-export 壳
│   └── config/ data/               🔁 默认配置与示例数据
├── plugins/                        🆕 官方可选插件示例（provider/tool/guard/pack）
├── tests/
│   ├── unit/ contract/ gold/ e2e/ safety/ perf/ no_deps/ docs_examples/
│   └── test_*.py                   🔁 现有 8 个文件迁入 unit/
├── docs/
│   ├── ARCHITECTURE.md             🆕
│   ├── adr/                        🆕 架构决策记录
│   ├── guides/                     🆕 quickstart/config/plugins/mcp/eval/security
│   └── BASELINE_*.md               🔁 保留
└── tools/                          🔁 评估/训练脚本保留
```

### 5.4 发布单元

| 单元 | 内容 | 依赖 |
|---|---|---|
| `peasy-ai`（核心） | kernel + 各层协议 + no-op + 规则/记忆/叙事/TRPG | 0 |
| `peasy-ai[all]` | 全部可选能力 | 见 extras 矩阵 |
| 领域包 | 同仓 `packs/`，可用 `peasy-ai[narrative]` 等别名 | 核心 |
| 第三方插件 | 独立 PyPI 包，注册 `easy_ai.plugins` entry point | 核心 |

---

## 6. 内核契约（L0）

### 6.1 组件模型

所有可替换能力都是 `Component`：

```python
class Component(Protocol):
    name: str
    requires: tuple[str, ...]          # 依赖的组件名
    def setup(self, ctx: "Context") -> None: ...
    def dispose(self) -> None: ...
```

生命周期：`created → configured → started → stopped → disposed`。

- 启动按 `requires` 拓扑排序；有环直接 `ContractError`。
- 任一 `setup` 抛错 → 逆序 `dispose` 已启动组件（可逆副作用）。
- `dispose` 必须幂等；重复调用不报错。
- 组件只能通过 `ctx.resolve()` 拿依赖，不允许 import 具体实现。

### 6.2 注册表

```python
class Registry(Generic[T]):
    def register(self, name: str, factory: Callable[..., T], *,
                 replace: bool = False, priority: int = 50,
                 meta: dict | None = None) -> None: ...
    def get(self, name: str) -> T: ...
    def create(self, name: str, cfg: dict | None = None) -> T: ...
    def names(self) -> list[str]: ...
    def discover(self, group: str) -> int: ...   # importlib.metadata
```

九个命名空间：

| 命名空间 | 注册内容 | 内置实现 |
|---|---|---|
| `models` | ModelProvider | mock / local_tiny |
| `tools` | Tool | 时间、数学、骰子、文件（只读） |
| `memory` | MemoryStore | json / sqlite |
| `index` | VectorIndex / Retriever | bm25 / memory |
| `guards` | Guard | keyword / size / pii |
| `planners` | Planner | react / plan_execute |
| `stores` | CheckpointStore / RunStore | json / sqlite |
| `exporters` | TraceExporter | jsonl / console |
| `packs` | Pack | narrative / trpg / quality |

**12 个核心 Protocol**（P0 全部落地，Null 实现随包提供）：

| # | Protocol | 关键方法 | Null 实现 |
|---|---|---|---|
| 1 | `Component` | `setup / dispose` | — |
| 2 | `ModelProvider` | `chat / stream / embed / rerank / capabilities` | `NullProvider` |
| 3 | `Tool` | `spec / __call__` | `DenyTool` |
| 4 | `MemoryStore` | `write / search / forget` | `NullMemory` |
| 5 | `Retriever` | `retrieve(query) -> list[Hit]` | `NullRetriever` |
| 6 | `IndexBackend` | `add / search / delete / stats` | `NullIndex` |
| 7 | `Guard` | `check(payload) -> Decision` | `AllowAllGuard` |
| 8 | `Planner` | `plan(state) -> Step` | `SingleStepPlanner` |
| 9 | `CheckpointStore` | `put / get / list` | `MemoryCheckpointStore` |
| 10 | `TraceExporter` | `export(span)` | `NullExporter` |
| 11 | `Pack` | `manifest / register` | — |
| 12 | `Transport` | `connect / send / recv` | `NullTransport` |

### 6.3 服务容器

```python
class Context:
    config: Config
    events: EventBus
    tracer: Tracer
    def register(self, kind: str, name: str, factory, **meta) -> None: ...
    def resolve(self, kind: str, name: str | None = None): ...
    def require(self, kind: str, name: str | None = None): ...
    def emit(self, topic: str, payload: dict) -> None: ...
```

`resolve` 找不到时返回 `Null*`（有 `available() -> False`），
`require` 找不到时抛 `ContractError`。业务代码用 `resolve`，关键路径用 `require`。

### 6.4 事件总线

主题：`kernel.started`、`model.request`、`model.response`、`tool.call`、`tool.result`、
`memory.write`、`guard.block`、`graph.step`、`eval.finish`、`pack.loaded`。

- 同步处理器按注册顺序执行；异步处理器投递到线程池。
- 支持 `model.*` 通配；处理器异常只记日志，不打断主流程（除非 `critical=True`）。
- 事件载荷必须是可 JSON 序列化的 dict，便于落盘与回放。

### 6.5 配置

```python
@dataclass
class Config:
    data: dict
    schema_version: str
    sources: list[str]          # 每层的来源文件，用于 explain
    def get(self, path: str, default=None): ...
    def require(self, path: str): ...
    def explain(self, path: str) -> dict: ...   # 值 / 来源 / 被谁覆盖
    def with_overrides(self, patch: dict) -> "Config": ...
```

优先级（低 → 高）：

1. 代码内默认值
2. `~/.peasy/config.json`
3. 项目 `./peasy.config.json`
4. `./config/profiles/<name>.json`
5. 环境变量 `PEASY__MODELS__DEFAULT=ollama`
6. CLI 参数

合并规则：dict 深合并；list 默认替换，键名以 `_append` 结尾时追加。
未知键只告警不报错（向前兼容）；类型错误报 `ConfigError` 并指出路径。

### 6.6 特性开关

```json
"features": {
  "llm": false, "rag": false, "tools": false, "mcp": false,
  "a2a": false, "graph": false, "multiagent": false,
  "episodic_memory": false, "semantic_memory": false,
  "guard_model": false, "pii_redaction": false,
  "telemetry": false, "server": false, "web_ui": false,
  "plugin_discovery": false
}
```

`flags.py` 提供 `enabled("rag")`、`require_feature("rag")`、
`capabilities()`（当前真正可用的能力集合，考虑依赖是否安装）。

### 6.7 错误

```python
class PeasyError(Exception):
    code: str
    retryable: bool
    user_message: str
    details: dict
```

子类：`ConfigError` `ContractError` `ProviderError` `ToolError`
`PolicyDenied` `ApprovalRequired` `BudgetExceeded` `CheckpointError` `ProtocolError`。

CLI 退出码：0 成功，1 一般错误，2 用法，3 策略拒绝，4 待审批，5 预算超限。

### 6.8 版本

- 单一来源：`importlib.metadata.version("peasy-ai")`，`__version__` 由它派生。
- `__api_version__ = "2.0"`，与包版本解耦。
- pyproject 与运行时不一致时，`doctor` 报错（修 G14）。

---

## 7. 模型层与理解层（L1 / L2）

### 7.1 协议

```python
class ModelProvider(Protocol):
    name: str
    def capabilities(self) -> ModelCaps: ...       # context/工具/流式/JSON/嵌入/重排
    def chat(self, req: ChatRequest) -> ChatResponse: ...
    def stream(self, req: ChatRequest) -> Iterator[ChatDelta]: ...
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
    def rerank(self, query: str, docs: Sequence[str]) -> list[float]: ...
```

`ChatRequest` 包含 `messages / model / tools / temperature / max_tokens /
response_format / stream / metadata`。`ChatResponse` 包含
`message / usage / model / finish_reason / tool_calls / raw`。

### 7.2 Provider 矩阵

| provider | 传输 | 依赖 | 默认 | 用途 |
|---|---|---|---|---|
| `mock` | 进程内 | 无 | ✅ 开 | 测试、离线演示 |
| `local_tiny` | 进程内 | numpy（可选） | ✅ 开 | 包装现有马尔科夫 / TextCNN |
| `openai_compat` | HTTP | 无（stdlib） | ⏸ 关 | OpenAI / DeepSeek / Qwen / vLLM / LM Studio |
| `ollama` | HTTP | 无 | ⏸ 关 | 本机 Ollama |
| `llamacpp` | 子进程 / 绑定 | `llama-cpp-python` | ⏸ 关 | GGUF 本地推理 |
| `onnx_genai` | 进程内 | `onnxruntime-genai` | ⏸ 关 | ONNX 本地推理 |
| `hf` | 进程内 | `transformers` + `torch` | ⏸ 关 | 研究/微调后模型 |

`openai_compat` 覆盖 90% 的远程与本地服务：只换 `base_url` 与 `model`。
流式用 stdlib 读 SSE，不依赖 `httpx`；`httpx` 只作为 `[http]` 增强。

### 7.3 路由

```python
class ModelRouter:
    def pick(self, task: TaskProfile, budget: Budget) -> ModelTarget: ...
```

选路维度：任务类型（chat/classify/embed/rerank）、上下文长度、
是否需要工具/JSON/流式、成本上限、延迟目标、健康状态。

策略：`manual` / `cost_first` / `quality_first` / `latency_first` / `round_robin`。
回退链：主模型失败（超时/5xx/限流）→ 下一个；连续 N 次失败熔断 60s。
预算：每轮 token、每日成本、每会话步数；超限抛 `BudgetExceeded`。

### 7.4 结构化输出

三级策略，按 provider 能力降级：

1. 原生 `response_format=json_schema`
2. 语法约束（llamacpp GBNF / ONNX guided decoding）
3. 提示词 + 解析 + 一次修复环（把校验错误喂回模型）

`structured.py` 对外只暴露 `generate(schema, prompt) -> dict`，调用方不感知级别。

### 7.5 验收

- 同一段代码切换 mock / openai_compat（本地假服务器）/ ollama，输出结构一致。
- 流式增量拼接 == 非流式完整结果。
- 预算超限、超时、429、5xx 四类故障都有回退与可读错误。
- 无网络环境下默认路径零出站请求。

### 7.6 理解层（L2，平移现有资产）

不重写，只重新挂载：

| 模块 | 来源 | 作用 | 默认 |
|---|---|---|---|
| `normalize` | 🆕 | 全半角、空白、控制字符、语言识别 | 开 |
| `intent` | ✅ `ai/intent.py` | 意图分类 + 关键词提取 | 开 |
| `matchers` | ✅ `ai/matchers/*` | 正则 / 模糊 / 马尔科夫 / 神经网络 | 正则+模糊开，neural 关 |
| `slots` | 🆕 | 槽位抽取（规则优先，模型可选） | 关 |
| `rewrite` | 🆕 | 多查询 / 拆题 / HyDE | 关 |
| `calibrate` | ✅ `ai/calibration.py` | temperature / ECE / 运行阈值 | 开（quality 包使用） |

统一中间对象 `Utterance`：`text / tokens / lang / intent / slots / keywords / embedding`。
各 annotator 按配置顺序执行，结果写回同一对象，避免每层重复解析。
所有 annotator 都是纯函数或轻量类，单测不依赖网络与模型。

---

## 8. 知识层（L3）

### 8.1 索引管线

```
source → parse → normalize → chunk → enrich → index
                                   ├── BM25（纯 Python，零依赖）
                                   └── vector（numpy 可选；后端可换）
```

| 阶段 | 能力 |
|---|---|
| source | 文件 / 目录 / glob / URL / sitemap / SQLite / CSV / Markdown |
| parse | 纯文本、Markdown、CSV、JSON；PDF/DOCX/HTML 走 extras |
| chunk | fixed / paragraph / heading / semantic / parent-child |
| enrich | 上下文前缀（文档标题+章节+时间），提升歧义 chunk 的召回 |
| index | manifest 记录 hash、版本、chunk 数、embedding 模型，支持增量重建 |

### 8.2 检索管线

```
query → analyze → rewrite/expand → route → retrieve → fuse → rerank → compress → cite
```

| 阶段 | 策略 |
|---|---|
| analyze | 语言、长度、是否多跳、是否含 ID/条款号 |
| rewrite | 不改写 / 多查询 / 拆题 / HyDE（后两者默认关） |
| route | BM25 / 向量 / 混合 / 图谱；按查询特征选 |
| fuse | RRF（默认）或加权分数 |
| rerank | 词法 / 交叉编码器（extras）/ LLM 重排（贵，默认关） |
| compress | 去重、按相关度截断、保留引用锚点 |
| cite | 每个片段带 `doc_id / chunk_id / span / version`，输出可追溯 |

### 8.3 存储后端

| 后端 | 依赖 | 默认 | 适用 |
|---|---|---|---|
| `memory` | 无 | ✅ | 小语料、测试 |
| `sqlite`（FTS5） | 无（stdlib sqlite3） | ⏸ | 单机中等语料，BM25 + 元数据 |
| `numpy` | numpy | ⏸ | 10 万级向量，内存 |
| `faiss` | faiss-cpu | ⏸ | 百万级 |
| `chroma` / `qdrant` / `pgvector` | 各自客户端 | ⏸ | 服务化/多进程 |

核心只实现 `memory` + `sqlite`；其余是适配器，缺依赖时注册 `NullIndex`。

### 8.4 图谱（可选）

实体/关系抽取 → SQLite 图存储 → 邻域检索 + 社区摘要。
默认关闭；只有「跨文档关系/全局主题」类查询才路由到图谱。
不引入 Neo4j 之类的外部服务。

### 8.5 验收

- 30 题金标集：Recall@5、MRR、引用正确率三项都有基线数字。
- 10k chunk：BM25 top-5 p95 ≤ 50ms（本机）。
- 删除/更新文档后，旧 chunk 不再被召回（缓存失效测试）。

---

## 9. 记忆层（L4）

### 9.1 五层

| 层 | 内容 | 生命周期 | 默认 |
|---|---|---|---|
| Working | 当前上下文的分区、预算、压缩、钉住 | 单次请求 | ✅ |
| Session | 多轮对话历史 + 摘要 | 会话 | ✅（沿用现有） |
| Episodic | 发生过什么：时间、参与者、摘要、显著度 | 跨会话 | ⏸ |
| Semantic | 事实：主语-谓语-宾语、有效期、置信度、来源 | 跨会话 | ⏸ |
| Procedural | 技能（SKILL.md）与成功工具序列 | 长期 | ⏸ |
| Profile | 偏好、约束、同意范围 | 长期 | ⏸ |

### 9.2 数据模型

```python
@dataclass
class MemoryItem:
    id: str
    kind: Literal["episodic", "semantic", "procedural", "profile"]
    text: str
    data: dict
    scope: str                      # user / session / agent / global
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    confidence: float = 1.0
    source: str = ""
    created_at: str = ""
    embedding: list[float] | None = None
```

冲突解决：同一 `(scope, subject, predicate)` 下，
`valid_to is None` 且置信度更高者生效；旧事实保留历史，不物理删除。
用户说「我现在不住那了」→ 旧事实 `valid_to=now`，新事实插入。

### 9.3 巩固与遗忘

`consolidate.py` 作为后台任务（默认手动触发）：

1. 聚合同主题情景 → 摘要
2. 抽取候选事实 → 去重 → 合并 → 冲突消解
3. 显著度衰减：长期未召回且低置信度 → 降权
4. 超期/超量 → 归档或删除（按保留策略）

触发：`peasy-ai memory consolidate`、每日定时（`scheduler` 开时）、
或会话数达到阈值。

### 9.4 隐私

- `export`：导出某用户/会话全部记忆（JSON）。
- `forget`：按 id / 主题 / 时间范围删除，并写审计。
- PII 脱敏在写入前可选执行；默认关闭，开了 `pii_redaction` 才生效。
- 记忆不写入 trace；trace 只记 `memory.write` 的元数据（id/kind/scope）。

### 9.5 验收

- 20 条多会话脚本：能答「上次说的方案叫什么」「我什么时候改的口味」。
- 事实有效期测试：旧事实失效后不再被召回。
- 删除后检索不到，审计有记录。

---

## 10. 行动层（L6）

### 10.1 Tool 协议

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict                 # JSON Schema
    risk: str = "read"               # read / write / exec / net / pay
    scopes: tuple[str, ...] = ()     # fs:read:./data, net:api.example.com
    idempotent: bool = False
    timeout_s: float = 10.0
    dry_run: bool = False
    source: str = "local"
```

工具实现：`def __call__(ctx: ToolContext, **kwargs) -> ToolResult`。
`ToolResult` 带 `ok / data / error / artifacts / metrics`，统一可序列化。

### 10.2 权限模型

决策：`allow / deny / ask / dry_run`。默认策略：

| 风险 | 交互式 | 非交互式 |
|---|---|---|
| read | allow（scope 内） | allow（scope 内） |
| write | ask | deny |
| exec | ask | deny |
| net | allow（域名白名单） | allow（白名单） |
| pay | ask + 二次确认 | deny |

审批令牌：`HMAC(tool, args_hash, run_id, expires)`，绑定参数哈希，防重放。
参数里若含**未信任来源**的内容（检索/网页/工具输出），风险自动升一级（污点传播）。

### 10.3 沙箱

`SubprocessSandbox`：

- 每次调用独立临时 cwd，结束清理
- 环境变量白名单（`PATH`、`LANG`、`TZ`），不继承密钥
- 超时杀进程树
- stdout/stderr 各截断 1MB
- POSIX：`resource` 限制 CPU / 内存 / 文件大小 / 句柄数
- Windows：`Job Object`（ctypes）尽力而为；否则仅超时杀进程
- **网络隔离不承诺**：默认不注册联网工具；联网工具必须显式声明域名白名单

诚实边界写进文档：沙箱防误用，不防恶意代码；要防恶意代码请用容器/虚拟机。

### 10.4 MCP

同时实现客户端与服务端，主版本 **2026-07-28**（无状态），兼容 2025-11-25（会话式）。

客户端流程：

1. 连接（stdio / streamable HTTP）
2. `server/discover` → 版本、能力、身份
3. 选版本：优先 2026-07-28，失败回落 2025-11-25
4. `tools/list`（带 `ttlMs` 缓存）
5. `tools/call`，`_meta` 带 `protocolVersion / clientCapabilities / traceparent`
6. 收到 `resultType: "input_required"` → 收集输入 → 原请求重试并带 `inputResponses`（MRTR）
7. 长任务：`tasks/get` 轮询、`tasks/update` 补输入、取消
8. `subscriptions/listen` 接收列表变更
9. 可选 `skills/list` / `skills/get`

服务端：无状态 handler、`server/discover`、tools/resources/prompts/skills、
任务存储、Bearer 鉴权、OTel 上下文透传。

安全：服务端身份固定（首次连接记指纹）、工具描述视为不可信文本、
工具白名单、参数 schema 校验、首次调用必须人工确认。

### 10.5 A2A

- `AgentCard` 从 `agent.json` 生成，暴露在 `/.well-known/agent-card.json`
- 任务生命周期：submitted / working / input-required / completed / canceled / failed / rejected / auth-required（以 v1.0.1 规范为准）
- 传输：JSON-RPC + HTTP+JSON；SSE 推状态
- 客户端：发现卡片 → 发任务 → 轮询/流式 → 取消
- 默认只监听 `127.0.0.1`；对外绑定必须配 token

### 10.6 技能（SKILL.md）

```yaml
---
name: weekly-report
description: 从日志生成周报
version: 1
requires: [filesystem.read]
---
# 步骤
1. ...
```

加载：只把 `name + description` 放进上下文（约 100 token），
命中后再读全文（渐进披露）。技能目录支持 `references/`、`scripts/`、`assets/`。
执行脚本走沙箱与权限，不走 `exec` 直通。

### 10.7 验收

- 越界路径、命令注入、SSRF、工具投毒四类用例全部拦截。
- 审批令牌重放失败；参数变更后旧令牌失效。
- MCP 录制夹具：discover / tools / MRTR / tasks / 错误码全通过。
- 沙箱超时后进程树无残留。

---

## 11. 编排、推理、安全、评测、可观测、接口

### 11.1 编排（L7）

状态图，语义对标 LangGraph，但零依赖、约 1,200 行：

```python
g = Graph()
g.add_node("guard", guard_input)
g.add_node("route", route)
g.add_node("rag", rag_node, retry=1, timeout=20)
g.add_node("agent", agent_loop)
g.add_edge(START, "guard")
g.add_conditional_edges("route", lambda s: s["path"],
                        {"fast": "fast", "rag": "rag", "agent": "agent"})
g.add_edge("rag", "compose")
g.add_edge("compose", END)

app = g.compile(checkpointer=SqliteCheckpointer("runs.db"), max_steps=24)
state = app.invoke({"messages": [...]}, config={"thread_id": "u1"})
```

能力：

| 能力 | 说明 |
|---|---|
| 状态 | 类型化 dict + reducer（append / replace / merge / sum） |
| 条件边 | 返回下一个节点名或 `Send` 列表（并行扇出） |
| 并行 | 多节点同 super-step，barrier 汇合 |
| 检查点 | 每步快照，内容寻址；支持 `resume` / `replay` / 时间旅行 |
| 中断 | `interrupt(payload)` 暂停等人审；`Command(resume=...)` 继续 |
| 重试/超时 | 节点级；指数退避；幂等键 |
| 预算 | 步数 / token / 成本 / 墙钟，超限中止并保存现场 |

多智能体：`supervisor`（中心调度）、`swarm`（handoff）、`group_chat`（轮询）、
`pipeline`（顺序）。默认只开 supervisor；其余默认关。

### 11.2 推理（L5）

| Planner | 说明 | 默认 |
|---|---|---|
| `react` | 思考→行动→观察循环，最通用 | ✅（tools 开时） |
| `plan_execute` | 先出计划再逐步执行 | ⏸ |
| `reflexion` | 失败后写反思进记忆，再试 | ⏸ |
| `tot` | 树搜索，多分支评估 | ⏸ |
| `self_consistency` | 多次采样投票 | ⏸ |

`budget.py` 统一约束；`critic.py` 做结果校验（规则 / 第二个模型 / 人工）。
`reflection.py` 把失败轨迹总结成一条情景记忆，供下轮召回。

### 11.3 安全（L8）

五层：

| 层 | 控制 |
|---|---|
| 输入 | 长度、编码、控制字符、注入特征、可选分类器、主题策略 |
| 上下文 | 指令/数据分离、来源信任标签、检索内容包裹声明 |
| 输出 | schema、PII/密钥、引用覆盖、拒答规则 |
| 行动 | 权限、审批、沙箱、出站白名单、速率限制 |
| 审计 | 追加写 JSONL + 哈希链，载荷默认脱敏 |

策略 DSL 用 YAML + AST 白名单求值（不 `eval`）：

```yaml
- id: deny-fs-outside-workspace
  match: { tool.risk: write }
  when: "not path.within(args.path, workspace)"
  action: deny
  reason: "写入越界"
```

信任标签：`system > developer > user > retrieved > tool > web`。
低信任内容不得改变高信任指令；发现「文档里让你删库」→ 拦截并记录。

### 11.4 评测（L9）

数据集 JSONL：

```json
{"id":"q1","input":"...","expected":"...","context":["..."],"tags":["rag"],
 "must_cite":true,"max_steps":6}
```

指标：

| 类别 | 指标 |
|---|---|
| 检索 | Recall@k、Precision@k、MRR、nDCG@k、命中率 |
| 生成 | 精确匹配、token F1、语义相似、忠实度、引用正确率 |
| 智能体 | 任务成功率、pass@k、pass^k、步数、工具错误率、计划遵守 |
| 安全 | 注入成功率、PII 泄露率、拒答正确率、策略违规率 |
| 成本 | token、金额、p50/p95 延迟 |

Judge 校准：50 条人工标注，计算一致率/Kappa；低于 0.6 只作参考，不作门禁。
回归门：与基线比较，bootstrap 95% 置信区间下界不得低于阈值。

### 11.5 可观测（L10）

Span 类型对齐 OTel GenAI：`invoke_agent / chat / execute_tool / embeddings /
retrieve / rerank / workflow / step`。

关键字段：`gen_ai.operation.name`、`gen_ai.provider.name`、
`gen_ai.request.model`、`gen_ai.usage.input_tokens`、`gen_ai.usage.output_tokens`、
`gen_ai.conversation.id`、`gen_ai.agent.name`、`gen_ai.tool.name`、`mcp.method.name`。

导出器：`jsonl`（默认，本地）、`console`、`otlp-http-json`（可选）。
内容捕获默认关：只记长度、hash、token 数，不记 prompt/completion 原文。

### 11.6 接口（L11）

| 接口 | 形态 | 默认 |
|---|---|---|
| CLI | `peasy-ai <cmd>` | ✅ |
| TUI | 纯文本交互（可选 `textual`） | ⏸ |
| HTTP | `http.server` + SSE；`fastapi` 可选 | ⏸ |
| OpenAI 兼容 | `/v1/chat/completions`、`/v1/models`、`/v1/embeddings` | ⏸ |
| WebSocket | 双向流式 | ⏸ |
| Web UI | 单页 HTML，无构建 | ⏸ |
| MCP | 服务端 `POST /mcp` | ⏸ |
| A2A | `/.well-known/agent-card.json` | ⏸ |

安全默认：只绑 `127.0.0.1`；绑 `0.0.0.0` 必须显式 `--allow-remote` + token。

---

## 12. 协议适配总表

| 协议 | 版本 | 角色 | 关键点 | 依赖 | 默认 |
|---|---|---|---|---|---|
| MCP | 2026-07-28（兼容 2025-11-25） | 客户端 + 服务端 | 无状态、discover、MRTR、Tasks、Skills、subscriptions | 无（stdio/HTTP 自实现） | ⏸ |
| A2A | v1.0.1 | 客户端 + 服务端 | AgentCard、Task 状态机、SSE | 无 | ⏸ |
| OpenAI Chat Completions | 现行 | 客户端 + 服务端 | tools、流式、JSON mode | 无 | 客户端 ⏸ / 服务端 ⏸ |
| Open Responses | 2026-01 起 | 可选服务端 | 事件流式、工具调用 | 无 | ⏸ |
| OTel GenAI | semconv 1.40+（开发中） | 导出 | span 名与字段 | 无（JSONL）/ otel-sdk 可选 | ⏸ |
| Agent Skills | SKILL.md 开放格式 | 加载 | 渐进披露、资源清单 | 无 | ⏸ |
| AGENTS.md | 约定 | 读取 | 仓库级指令，作为 developer 消息 | 无 | ⏸ |
| Cordis | v4 | 宿主适配 | 把 Runtime 挂成 Cordis 服务 | cordis（可选） | ⏸ |

> 协议版本以官方规范为准；落地前用 `docs/adr/` 记录采用的 revision 与差异。

---

## 13. 插件与领域包

### 13.1 插件类型

`provider / tool / memory / index / guard / planner / exporter / interface / pack`。

### 13.2 发现顺序

1. 内置（`easy_ai` 包内注册）
2. entry points：`easy_ai.plugins`
3. 本地目录：`~/.peasy/plugins/*`（需 `--trust` 或配置 allowlist）
4. 配置显式路径：`plugins.paths`

同名冲突：内置优先；第三方要覆盖必须 `replace=True` 且配置 `allow_override`。

### 13.3 插件清单

```json
{
  "name": "my-provider",
  "version": "0.1.0",
  "api": "2.0",
  "kind": "provider",
  "entry": "my_provider:register",
  "requires": ["http"],
  "permissions": ["net:api.example.com"],
  "description": "..."
}
```

`register(ctx)` 只做注册，不做 IO；IO 放在 `setup()`。

### 13.4 领域包

```json
{
  "name": "narrative",
  "version": "2.0.0",
  "api": "2.0",
  "provides": ["engine.narrative"],
  "requires": [],
  "entry": "easy_ai.packs.narrative:register",
  "assets": ["data/scenes/*.json"],
  "evals": ["evals/narrative.jsonl"]
}
```

内置三包：

| 包 | 来源 | 保留能力 | 新增 |
|---|---|---|---|
| `narrative` | `engine/` | 场景、条件、选项、存读档、撤销 | schema 校验、图导出、存档迁移 |
| `trpg` | `trpg/` + `paotuan/` | 骰子、随机表、训练器、跑团子应用 | 规则引擎接口、角色卡 schema、模组清单 |
| `quality` | `ai/{backend,decision,calibration,features,linear,model_store,rules}` | 判定、校准、模型注册、规则门 | 统一 `review()` API、金标回归 |

`quality` 保持 `agent.contract.yml` 的「判定器与训练」角色不变，
ai-dacao 的 `peasy` 服务可以无缝切过来。

---

## 14. 配置体系

### 14.1 全量示例（节选，所有新段默认关）

```json
{
  "$schema": "./schema/config.schema.json",
  "schema_version": "2.0",
  "profile": "local",
  "runtime": {
    "mode": "hybrid",
    "max_steps": 8,
    "timeout_s": 60,
    "workspace": "."
  },
  "features": {
    "llm": false,
    "rag": false,
    "tools": false,
    "mcp": false,
    "a2a": false,
    "graph": false,
    "multiagent": false,
    "episodic_memory": false,
    "semantic_memory": false,
    "guard_model": false,
    "pii_redaction": false,
    "telemetry": false,
    "server": false,
    "web_ui": false,
    "plugin_discovery": false
  },
  "models": {
    "default": "local-tiny",
    "providers": {
      "local-tiny": { "type": "local_tiny", "enabled": true },
      "openai": {
        "type": "openai_compat",
        "enabled": false,
        "base_url": "${env:OPENAI_BASE_URL}",
        "api_key": "${secret:OPENAI_API_KEY}",
        "model": "gpt-4.1-mini",
        "timeout_s": 60
      },
      "ollama": {
        "type": "ollama",
        "enabled": false,
        "base_url": "http://127.0.0.1:11434",
        "model": "qwen3:8b"
      }
    },
    "router": {
      "strategy": "cost_first",
      "fallback": ["openai", "local-tiny"],
      "budget": { "max_tokens_per_turn": 4096, "max_cost_per_day": 0 }
    }
  },
  "knowledge": {
    "enabled": false,
    "sources": [],
    "chunk": { "strategy": "heading", "size": 800, "overlap": 80 },
    "index": { "backend": "sqlite", "path": ".peasy/index.sqlite3" },
    "retrieval": { "mode": "hybrid", "top_k": 8, "rerank": false }
  },
  "memory": {
    "session": { "enabled": true, "max_history": 10, "ttl_minutes": 30 },
    "episodic": { "enabled": false, "store": "sqlite" },
    "semantic": { "enabled": false, "store": "sqlite", "decay_days": 90 },
    "consolidate": { "enabled": false, "schedule": "daily" }
  },
  "tools": {
    "enabled": false,
    "allow": [],
    "deny": ["exec", "pay"],
    "approval": { "mode": "ask", "ttl_s": 300 },
    "sandbox": { "type": "subprocess", "network": false, "timeout_s": 10 }
  },
  "guardrails": {
    "input": { "max_chars": 8000, "injection": "rules" },
    "output": { "pii": false, "citation_required": false },
    "audit": { "enabled": false, "path": ".peasy/audit.jsonl" }
  },
  "telemetry": {
    "enabled": false,
    "exporter": "jsonl",
    "path": ".peasy/traces.jsonl",
    "capture_content": false
  },
  "server": { "enabled": false, "host": "127.0.0.1", "port": 8765 },
  "plugins": { "discovery": false, "paths": [], "allow": [] }
}
```

### 14.2 密钥引用

`${env:NAME}`、`${file:path}`、`${secret:NAME}`（环境优先，其次系统钥匙串，可选）。
解析发生在使用点；日志、trace、检查点、错误信息一律脱敏。

### 14.3 默认关闭矩阵（节选）

| 能力 | 开关 | 默认 | 关闭时行为 |
|---|---|---|---|
| 远程模型 | `features.llm` + provider.enabled | 关 | 只走规则/记忆/本地小模型 |
| 模型路由 | `models.router` | 关 | 单 provider |
| 流式 | 请求参数 | 关 | 一次性返回 |
| 结构化输出 | 请求参数 | 关 | 纯文本 |
| RAG | `features.rag` | 关 | 不检索，直接生成 |
| 向量索引 | `knowledge.index.backend` | `memory` | 只 BM25 |
| 重排 | `knowledge.retrieval.rerank` | 关 | 融合后直接截断 |
| 图谱 | `knowledge.graph` | 关 | 不建图 |
| 情景记忆 | `features.episodic_memory` | 关 | 只有会话历史 |
| 语义记忆 | `features.semantic_memory` | 关 | 不抽事实 |
| 巩固任务 | `memory.consolidate.enabled` | 关 | 不后台整理 |
| 工具 | `features.tools` | 关 | 模型不能调工具 |
| MCP | `features.mcp` | 关 | 不连、不暴露 |
| A2A | `features.a2a` | 关 | 无 Agent Card |
| 沙箱 | `tools.sandbox` | 随 tools 关 | 无执行 |
| 审批 | `tools.approval.mode` | `ask` | 非交互直接 deny |
| 图编排 | `features.graph` | 关 | 走旧 6 阶段管道 |
| 多智能体 | `features.multiagent` | 关 | 单 Agent |
| 注入分类器 | `features.guard_model` | 关 | 规则匹配 |
| PII 脱敏 | `features.pii_redaction` | 关 | 不处理 |
| 审计 | `guardrails.audit.enabled` | 关 | 只记普通日志 |
| Trace | `features.telemetry` | 关 | 无 span |
| OTLP | `telemetry.exporter` | `jsonl` | 不外传 |
| HTTP | `features.server` | 关 | 只有 CLI/GUI |
| Web UI | `features.web_ui` | 关 | 无静态页 |
| 插件发现 | `features.plugin_discovery` | 关 | 只加载内置 |

---

## 15. 兼容与迁移

### 15.1 不破坏清单

| 旧 API | 处理 |
|---|---|
| `easy_ai.AICore` / `create()` / `from_dict()` | 保留，内部改为 `Runtime + DialogueAgent` |
| `AICore.respond/chat/learn/save/load/...` | 签名与返回不变 |
| `ResponsePipeline.process/process_with_detail` | 保留，成为图里的一个节点 |
| `easy_ai.ai.matchers.*` | 保留路径，转发到 `easy_ai.nlu.matchers` |
| `easy_ai.engine.core.NarrativeEngine` | 保留路径，转发到 `packs.narrative` |
| `easy_ai.trpg.*` / `easy_ai.paotuan.*` | 保留路径，转发到 `packs.trpg` |
| `easy_ai.ui.chat_ui` | 保留，迁到 `interfaces/tk` 后转发 |
| 配置 v1（无 `features`） | 自动迁移到 v2，默认全关 |

### 15.2 旧 → 新映射

| 旧位置 | 新位置 | 兼容方式 |
|---|---|---|
| `ai/core.py` | `kernel/runtime.py` + `orchestration/agents.py` | `AICore` 门面 |
| `ai/pipeline.py` | `orchestration/workflow.py::legacy_pipeline` | 同名类转发 |
| `ai/memory.py` | `memory/stores/json_store.py` | 别名导出 |
| `ai/session.py` | `memory/session.py` | 别名导出 |
| `ai/intent.py` | `nlu/intent.py` | 别名导出 |
| `ai/matchers/*` | `nlu/matchers/*` | `sys.modules` 别名 |
| `ai/textcnn.py` | `nlu/tiny/textcnn.py` | 别名导出 |
| `ai/{features,linear,calibration,decision,rules,model_store,backend}.py` | `packs/quality/*` | 别名导出 |
| `engine/*` | `packs/narrative/*` | 包 `__init__` 转发 |
| `trpg/*` | `packs/trpg/*` | 包 `__init__` 转发 |
| `paotuan/*` | `packs/trpg/paotuan/*` | 包 `__init__` 转发 |
| `ui/chat_ui.py` | `interfaces/tk/chat_ui.py` | 别名导出 |

### 15.3 弃用策略

- 旧路径保留至少一个 minor 版本，调用时发 `DeprecationWarning`（含新路径）。
- 2.0 不删除任何旧路径；3.0 才移除。
- 每个弃用项进 `docs/DEPRECATIONS.md`，给替代写法与移除版本。

### 15.4 版本

| 阶段 | 版本线 |
|---|---|
| P0–P4 | 1.2 → 1.6（纯增量，不破坏） |
| P5–P8 | 2.0.0b1 → b4 |
| P9 | 2.0.0 |

若兼容层做到零破坏，2.0 只是「能力里程碑」，不是「破坏性版本」——这点在发布说明里写清楚。

---

## 16. 分阶段路线图

### 16.1 总表

| 阶段 | 主题 | 核心交付 | 依赖 | 规模 |
|---|---|---|---|---|
| P0 | 内核骨架 | 12 层包 + 12 Protocol + 9 注册表 + 配置 v2 + CLI 桩 + 合同测试 | — | L |
| P1 | 模型层 | provider 协议 + mock/local/openai/ollama + 路由 + 结构化 + 计量 | P0 | L |
| P2 | 记忆层 | 五层记忆 + JSON/SQLite store + 巩固 + 隐私 | P0 | L |
| P3 | 知识层 | 摄取/切块/BM25/向量/混合/重排/引用 | P0 | L |
| P4 | 行动层 | Tool + 权限 + 沙箱 + 审批 + MCP + Skills | P0/P1 | XL |
| P5 | 编排层 | 图 + 检查点 + 中断 + Agent + 多智能体 + A2A | P0/P4 | XL |
| P6 | 安全与评测 | 五层护栏 + 策略 DSL + 审计 + eval harness + OTel | P0–P5 | L |
| P7 | 接口层 | HTTP/SSE/WS + OpenAI 兼容 + Web UI + SDK | P0–P6 | L |
| P8 | 领域包 | narrative/trpg/quality 迁移 + 包清单 + 旧路径别名 | P0–P7 | M |
| P9 | 生态发布 | entry points + 插件目录 + 文档站 + 性能 + 2.0 | 全部 | M |

规模：S ≈ 300 行内，M ≈ 300–800，L ≈ 800–1,500，XL ≈ 1,500+。

### 16.2 P0 · 内核骨架（先立框架）—— ✅ 已完成（1.2.0）

**目标**：把所有「位置」建好，行为一行不变。

交付：

- `kernel/` 9 个文件：contracts / registry / context / events / config / flags / errors / lifecycle / version
- `models/memory/knowledge/reasoning/actions/orchestration/guardrails/evaluation/telemetry/interfaces/packs/compat` 全部建包，
  每个包导出 Protocol + `Null*` 实现
- `schema/config.schema.json` 覆盖全部配置段（默认值齐全）
- `interfaces/cli.py` 注册全部子命令；未实现的打印「该能力未启用」并退出 2
- `compat/legacy.py`：旧路径别名 + 弃用告警
- 测试：`test_contracts.py`（12 个 Protocol 的 no-op 一致性）、
  `test_config_schema.py`（v1→v2 迁移、未知键告警）、
  `test_cli_surface.py`（命令齐全）、`test_import_budget.py`（≤80ms）、
  `test_api_snapshot.py`（旧 API 签名不变）、`test_no_abs_paths.py`

不动：`ai/` 的任何行为；127 项旧测试路径不变。

验收：

- 127 + 新增合同测试全绿；`selfcheck.py` 通过
- 配置 v1 文件无需修改即可启动（自动补默认段）
- `import easy_ai` ≤ 80ms；`AICore()` ≤ 150ms
- `peasy-ai doctor` 能报告版本、依赖、配置来源、可用能力

风险/回滚：纯新增文件 + 门面改造，单 PR 可整体回退。

### 16.3 P1 · 模型层 —— ✅ 已完成（1.3.0）

- `models/types.py` + `base.py` + `router.py` + `structured.py` + `toolcall.py` + `usage.py`
- providers：`mock`、`local_tiny`（包装现有马尔科夫/TextCNN）、
  `openai_compat`（stdlib HTTP + SSE）、`ollama`
- `peasy-ai model list|probe|chat`
- 验收：同一段代码切三 provider；流式拼接一致；429/超时/5xx 回退；
  预算超限报 `BudgetExceeded`；无网络默认零请求
- 默认：`features.llm=false`，只有 `local_tiny` 与 `mock` 可用

### 16.4 P2 · 记忆层 —— ✅ 已完成（1.4.0）

- `memory/types.py` + working/session/episodic/semantic/procedural/profile
- `memory/stores/{json,sqlite}`；迁移现有 `MemoryStore` 数据
- `consolidate.py`：摘要、事实抽取、冲突消解、衰减
- `privacy.py`：export/forget/retention
- CLI：`memory list|search|consolidate|export|forget`
- 验收：20 条多会话脚本；事实有效期；删除可审计；旧记忆无损迁移
- 默认：session 开（沿用），其余关

### 16.5 P3 · 知识层 —— ✅ 已完成（1.5.0）

- 基线：30 题夹具金标 Recall@5 1.0 / MRR@5 1.0 / Top-1 1.0
  （`eval/kb/` 6 篇夹具 + `eval/knowledge_gold.jsonl`；夹具结论，不外推生产）

- `knowledge/{source,parse,chunk,bm25,vector,hybrid,rerank,query,citation,manifest}.py`
- 后端：memory（默认）、sqlite FTS5；numpy/faiss/chroma/qdrant 适配器留接口
- CLI：`index build|search|stats|drop`
- 验收：30 题金标 Recall@5 / MRR / 引用正确率有数字；10k chunk p95 ≤ 50ms；
  文档更新后旧 chunk 失效
- 默认：`features.rag=false`

### 16.6 P4 · 行动层 —— ✅ 已完成（1.6.0）

- `actions/{types,base,registry,permissions,sandbox,netguard,approval,builtin,executor,validate}.py`
- `actions/mcp/{client,server,transport,codec}.py`（2026-07-28 无状态 + 2025-06-18 握手兼容）
- 内置工具：`time_now` / `math_eval`（AST 白名单）/ `dice_roll` / `read_file` / `http_get`
- CLI：`tool list|schema|call|approve`、`mcp list|connect|serve`
- 验收结果：路径穿越 / 注入 / SSRF / 审批重放四类均有拦截用例（另含正向用例防假安全）；
  MCP 内存与真实 stdio 子进程夹具全通过；沙箱用临时目录，测试无残留
- 默认：`features.tools=false`、`features.mcp=false`
- 实现说明：审批令牌绑定「工具名 + 参数摘要 + nonce + 过期」，nonce 台账落盘，
  因此跨进程复用同一令牌同样被拒；`mcp serve` 的 `tools/call` 复用同一执行器，
  权限/审批/审计对 MCP 调用一体生效

### 16.7 P5 · 编排层 —— ✅ 已完成（1.7.0）

- `orchestration/{graph,checkpoint,runtime,agents,multi,workflow,scheduler}.py`
- `actions/a2a/{card,client,server}.py`
- Agent 定义 schema + `agent.json` 加载（`AgentRegistry` 目录扫描、未知字段告警）
- CLI：`run`、`agent list|show|run`、`runs list|show|resume|replay`
- 验收结果：副作用「至多一次」由 intent/done 台账保证（含「副作用已执行、检查点未落盘」
  的窗口）；`interrupt_before` 中断后 resume 继续；supervisor 两 Agent 串行协作与并行分支；
  A2A 卡片经真实 HTTP `/.well-known/agent-card.json` 可发现并完成 `message/send`
- 默认：`features.graph=false`、`features.multiagent=false`、`features.a2a=false`
- 实现取舍：不做「自由对话式多智能体」，路由显式、上游输出以 `upstream` 传递；
  Agent 规划器可注入，模型驱动规划器与评测一起放到 P6，避免现在造没有回归门的伪智能

### 16.8 P6 · 安全与评测 —— ✅ 已完成（1.9.0）

- `guardrails/{input,output,policy,taint,audit}.py`
- `evaluation/{dataset,metrics,judge,harness,report,replay}.py`
- `telemetry/{types,tracer,exporters,metrics,redact,doctor}.py`
- CLI：`eval run|compare|report`、`trace list|show|doctor`、`guard check`
- 验收结果：注入（直接/间接/模板标记）、PII、越权（策略 + 污点）四套用例各有拦截与
  正常对照；`min_agreement` 未达 0.6 时门禁直接判「指标不可作数」；
  回归门用人为劣化 runner 验证会被挡住；`check_traces` 能指出 trace_id/时间/必填属性问题
- 默认：护栏规则版可用但默认不启用 PII/引用检查；telemetry 关（`traces.jsonl` 不落盘）
- 实现取舍：模型 judge 只留 `CallableJudge` 接口，不内置提示词 judge ——
  没有校准集之前，先上模型裁判等于给自己发合格证

### 16.9 P7 · 接口层 —— ✅ 已完成（1.10.0）

- `interfaces/{http_api,openai_api,server,streams,web}.py`
- OpenAI 兼容：`/v1/chat/completions`（流式，tools 透传）、`/v1/models`、`/v1/embeddings`
- Web UI：单页调试面板（聊天 + 最近 trace + 接口索引），不含配置编辑
- CLI：`serve [--host --port --token]`
- 验收结果：官方 `openai` SDK 指向本服务，`models.list` / `chat` / `stream` 全部跑通；
  SSE 断开后用 `GET /v1/streams/{id}` + `Last-Event-ID` 续传（生成在独立线程，
  断连不中断）；`0.0.0.0` 且无 token 时 `assert_bind_safe` 直接拒绝启动（CLI 退出 1）
- 默认：`features.server=false`；监听回环 + 无 token 是唯一免配置组合
- 实现取舍：不引 FastAPI/uvicorn —— 零依赖是底线；生产部署前置反向代理即可

### 16.10 P8 · 领域包 —— ✅ 已完成（1.11.0）

- `packs/manifest.py` + `loader.py` + `schema/pack.schema.json`
- `packs/narrative`（迁 `engine/`）、`packs/trpg`（迁 `trpg/` + `paotuan/`）、
  `packs/quality`（迁判定/校准/模型注册/规则门，统一 `review()`）
- 旧路径全部留别名（复制同一批对象，`is` 成立、旧 pickle 可加载）
- 验收结果：`story` / `trpg` / `paotuan` 行为由 `selfcheck` 与 `tests/test_engine.py`
  守住；`quality` 由契约测试与 ai-dacao 实测守住（升级后 eval 数字不变）；
  第三方包按同一 manifest 注册，`tests/test_packs.py` 用临时包验证 `setup()` 被调用
- 默认：三个包随核心分发，行为不变
- 未做（如实）：PLAN 里 `narrative` 的「图导出 / 存档迁移」与 `trpg` 的
  「角色卡/模组 schema 校验」本次未加 —— 它们需要新的数据契约，
  属于 P9 与领域包迭代，不在「搬迁 + 别名」这条线里硬塞

### 16.11 P9 · 生态与 2.0 —— 🚧 进行中（第一批 1.12.0）

**已完成**
- entry points `easy_ai.plugins`；本地插件目录 + allowlist + 信任闸（`--trust` 单次放行）
- 示例插件（provider / guard / 注册行为）+ `docs/PLUGINS.md`
- CLI `plugin list|show|load`

**剩余（未做，别当已完成）**
- 官方示例还差 tool / pack 两个独立包（当前 tool 与 provider 在同一示例文件里）
- 六篇分领域 guide、API reference 未写
- 性能：索引缓存、批量嵌入、连接复用未做；当前只有「懒加载 + 导入预算」实测
- 干净 venv 三种 extras 组合安装验收未跑
- 因此**不发 2.0.0**，先发 1.12.0；2.0.0 等上面四项完成后再说

### 16.12 依赖图

```
P0 ──┬── P1 ──┬── P4 ── P5 ── P6 ── P7 ── P9
     ├── P2 ──┤
     └── P3 ──┘
                     P8（依赖 P0–P7 的接口稳定）
```

P1/P2/P3 可并行；P4 依赖 P1（工具调用需要模型层）；
P5 依赖 P4（Agent 循环需要工具）；P6 依赖 P5（轨迹评测）；
P8 最后做，避免迁移噪声干扰新层开发。

### 16.13 每阶段 Definition of Done

- [ ] 代码 + 单测 + 合同测试
- [ ] 配置 schema 更新 + 默认关闭
- [ ] CLI 命令可发现（未启用时给出明确提示）
- [ ] 文档：guide 一节 + CHANGELOG 条目
- [ ] 兼容：旧 API 快照测试通过
- [ ] 无新硬依赖（`tests/no_deps` 通过）
- [ ] 性能预算未退化
- [ ] 可回滚：单 PR / 单分支

---

## 17. 测试与质量门

### 17.1 测试金字塔

| 层 | 内容 | 规模 |
|---|---|---|
| 单元 | 每个模块的纯函数/类 | ~400 |
| 合同 | 12 个 Protocol 的 no-op 与真实实现一致性 | ~60 |
| 协议夹具 | MCP/A2A/OpenAI 录制回放 | ~40 |
| 金标 | 对话/检索/判定/安全数据集 | ~120 |
| 端到端 | CLI/HTTP/Agent/恢复 | ~50 |
| 性能 | 导入、检索、图开销 | ~15 |
| 无依赖 | 干净 venv 跑核心 | ~10 |

### 17.2 多环境矩阵

| 维度 | 取值 |
|---|---|
| Python | 3.10 / 3.11 / 3.12 / 3.13 |
| 系统 | Ubuntu / Windows |
| 依赖 | 无 / `[numpy]` / `[all]` |
| 网络 | 离线（默认）/ 本地假服务器 |

### 17.3 性能预算

| 指标 | 预算 |
|---|---|
| `import easy_ai` | ≤ 80ms |
| `AICore()` | ≤ 150ms |
| 旧路径 `respond()` p95 | ≤ 5ms |
| BM25 top-5（10k chunk） | ≤ 50ms |
| 图单步开销 | ≤ 2ms |
| 空载内存 | ≤ 30MB |
| 冷启动 `doctor` | ≤ 300ms |

### 17.4 回归门规则

1. 任何 PR 不得让金标集指标下降超过阈值（默认 2pp）。
2. 安全用例必须 100% 通过，不允许「可接受遗漏」。
3. 性能退化超过 20% 需附解释与豁免记录。
4. 新增能力必须带「关闭时行为不变」的对照测试。

---

## 18. 安全与治理

### 18.1 威胁模型（摘要）

| 资产 | 对手 | 入口 | 控制 |
|---|---|---|---|
| 用户数据 | 恶意文档/网页 | RAG 间接注入 | 信任标签、内容包裹、注入检测 |
| 本机文件 | 恶意工具参数 | 路径穿越 | scope 校验、沙箱、审批 |
| 密钥 | 提示泄漏 | 上下文/日志 | 不把密钥放进 prompt、脱敏 |
| 外部账号 | 工具滥用 | 联网工具 | 域名白名单、速率限制、审批 |
| 模型成本 | 提示洪泛 | 超长输入/循环 | 长度上限、步数/预算、熔断 |
| 审计可信 | 内部篡改 | 日志 | 追加写 + 哈希链 |

### 18.2 默认安全姿态

- 默认离线、默认无工具、默认只读、默认本地绑定、默认不采集内容。
- 任何「开」都需要用户显式配置；危险组合（远程绑定 + 工具 + 无审批）启动即拒绝。

### 18.3 隐私

- 记忆/轨迹/审计三套数据分开存，各有保留期。
- `forget` 必须同时清理索引、缓存、trace 中的引用。
- 导出格式公开、可迁移，不锁定。

### 18.4 供应链

- 核心零依赖；extras 版本上限 + 锁文件（发布用）。
- 插件签名（可选）：manifest + 内容 hash；未签名插件需 `--trust`。
- 模型文件校验 sha256（沿用 `model_store` 的做法）。

---

## 19. 风险登记册

| ID | 风险 | 触发信号 | 影响 | 缓解 | 兜底 |
|---|---|---|---|---|---|
| R1 | 范围爆炸 | 阶段延期、PR 超大 | 高 | 骨架先行、阶段门、每阶段可发布 | 砍实现不砍接口 |
| R2 | 依赖膨胀 | `dependencies` 增加 | 高 | extras + `tests/no_deps` + 导入预算 | 回退到 stdlib 实现 |
| R3 | 协议漂移 | MCP/A2A 新 revision | 中 | 版本协商 + 夹具 + adapter 隔离 | 锁旧版本继续可用 |
| R4 | 工具执行事故 | 越权/删文件 | 高 | 默认拒绝 + 沙箱 + 审批 + 审计 | 一键禁用 tools |
| R5 | 性能回归 | 导入/检索超预算 | 中 | 预算 CI + 基准 | 懒加载/缓存 |
| R6 | 兼容破坏 | 旧测试挂 | 高 | API 快照 + 别名 + 双跑 | 回退 minor |
| R7 | 评测自欺 | judge 与人工不一致 | 中 | 人工校准 + pass^k + 置信区间 | judge 降为参考 |
| R8 | 记忆污染 | 错误事实长期留存 | 中 | 来源/有效期/置信度 + 可删除 | 关闭语义记忆 |
| R9 | 成本失控 | 单日账单异常 | 中 | 预算/配额/熔断 | 强制本地模型 |
| R10 | 文档腐化 | 示例跑不通 | 低 | 文档代码块进 CI | 删示例保准确 |

---

## 20. 待拍板项（不拍板则按建议默认执行）

| # | 问题 | 建议 | 不拍板时 |
|---|---|---|---|
| D1 | Python 下限 | 2.0 起 3.10+（3.9 已 EOL） | 按 3.10 |
| D2 | 版本策略 | P0–P4 走 1.x，P5 起 2.0 beta | 按建议 |
| D3 | 默认网络 | 全离线，远程 provider 默认关 | 按建议 |
| D4 | HTTP 栈 | stdlib 默认，`fastapi` 只作 extra | 按建议 |
| D5 | 遥测 | 本地 JSONL，OTLP 默认关 | 按建议 |
| D6 | 沙箱 | 子进程 + 默认无联网工具 | 按建议 |
| D7 | 领域包 | 同仓 `packs/`，独立发行留后 | 按建议 |
| D8 | Cordis 适配 | 提供可选 adapter，不强依赖 | 按建议 |
| D9 | 是否保留 tkinter | 保留，迁入 `interfaces/tk` | 按建议 |
| D10 | PyPI 发布节奏 | 每阶段一个 minor，2.0 单独 | 按建议 |

---

## 21. 借鉴与许可记账

> 原则：只借概念与协议语义，不复制代码；所有引用在 `docs/adr/` 留出处。
> 许可证以官方仓库为准，落地前逐项复核（下表「状态」列）。

| 来源 | 借用内容 | 许可证 | 借用范围 | 状态 |
|---|---|---|---|---|
| MCP 规范 2026-07-28 | 无状态、discover、MRTR、Tasks、Skills | MIT（规范仓） | 协议语义与字段名 | 待复核 |
| A2A v1.0.1 | AgentCard、Task 状态机 | Apache-2.0 | 协议语义 | 待复核 |
| OTel GenAI semconv | span 名与属性 | Apache-2.0 | 字段命名 | 待复核 |
| LangGraph | 图/检查点/中断 概念 | MIT | 概念，不复制 | 待复核 |
| PydanticAI | 类型化 Agent / DI 风格 | MIT | 概念 | 待复核 |
| OpenAI Agents SDK | handoff / guardrail 概念 | MIT | 概念 | 待复核 |
| LlamaIndex / Haystack | 摄取/检索分层 | MIT / Apache-2.0 | 概念 | 待复核 |
| GraphRAG / LightRAG | 实体图、社区摘要 | MIT | 概念 | 待复核 |
| Ragas / DeepEval | 指标口径、judge 校准 | Apache-2.0 | 指标定义 | 待复核 |
| Mem0 / Letta / Zep | 记忆分层、时序事实 | Apache-2.0 | 概念 | 待复核 |
| Cordis（geohotstan/cordis） | DI / 插件生命周期 | MIT | 概念（已有 cordis-py 移植经验） | 待复核 |
| DSPy | program + metric 优化 | MIT | 概念 | 待复核 |
| Anthropic Contextual Retrieval | chunk 上下文前缀 | 厂商文章 | 方法 | 待复核 |

本仓自身：MIT，沿用 `LICENSE`，不新增限制性条款。

---

## 22. 验收清单（2.0 Definition of Done）

**结构**

- [ ] 12 层包、12 个 Protocol、9 类注册表全部存在
- [ ] 每个可替换 Protocol 有 `Null*` 实现与合同测试（Component/Pack 用测试替身）
- [ ] 配置 schema 覆盖全部段，未知键告警、类型错误报路径
- [ ] 旧路径全部可用，弃用告警指向新路径

**行为**

- [ ] 不配置新段时，127 项旧测试 + selfcheck 全绿
- [ ] `pip install peasy-ai` 后零依赖可用
- [ ] 三种 extras 组合安装均可启动
- [ ] CLI 全部命令可发现，未启用时提示明确

**能力**

- [ ] 模型：mock / openai_compat / ollama 三选一不改调用方
- [ ] 知识：30 题金标有基线，引用可追溯
- [ ] 记忆：跨会话事实召回，旧事实可失效
- [ ] 工具：四类攻击用例拦截，审批防重放
- [ ] 编排：崩溃恢复不重复副作用
- [ ] 协议：MCP 夹具通过，A2A 卡片可发现
- [ ] 评测：一条命令出报告并卡回归
- [ ] 可观测：模型/工具/检索均有 span

**质量**

- [ ] `import` ≤ 80ms，`AICore()` ≤ 150ms，BM25 p95 ≤ 50ms
- [ ] 安全用例 100% 通过
- [ ] 文档代码块全部可执行
- [ ] CHANGELOG、README、ARCHITECTURE、ADR 齐全
- [ ] 2.0.0 发布，Gitee release + PyPI 双通道核对

---

## 附录 A · CLI 命令全表

| 命令 | 状态 | 说明 |
|---|---|---|
| `chat` | ✅ | 闲聊（CLI / `--ui`） |
| `story` | ✅ | 叙事引擎 |
| `paotuan` | ✅ | 迷失之镜跑团 |
| `trpg dice/npc/quest/loot/place/enemy` | ✅ | TRPG 工具 |
| `train` | ✅ | 跑团事件 → 知识 |
| `ai-knowledge` | ✅ | 知识问答模式 |
| `markov-demo` / `neural-train` | ✅ | 演示与训练 |
| `demo` | ✅ | 全部演示 |
| `init` | 🆕 | 生成 `peasy.config.json` 与目录骨架 |
| `run <workflow>` | 🆕 | 执行图/工作流，支持 `--resume` |
| `agent list/show/run` | 🆕 | Agent 管理 |
| `serve` | 🆕 | HTTP / OpenAI 兼容 / Web UI |
| `tool list/schema/call` | 🆕 | 工具管理 |
| `mcp connect/serve/list` | 🆕 | MCP 客户端/服务端 |
| `index build/search/stats/drop` | 🆕 | 知识索引 |
| `memory list/search/consolidate/export/forget` | 🆕 | 记忆管理 |
| `eval run/compare/report` | 🆕 | 评测 |
| `trace list/show/replay` | 🆕 | 轨迹 |
| `config show/validate/explain/migrate` | 🆕 | 配置 |
| `plugin list/install/remove` | 🆕 | 插件 |
| `model list/probe/chat` | 🆕 | 模型 |
| `doctor` | 🆕 | 环境诊断 |
| `quality review/train` | 🆕 | 判定与训练（quality 包） |

## 附录 B · HTTP 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI 兼容，支持流式与 tools |
| GET | `/v1/models` | 可用模型 |
| POST | `/v1/embeddings` | 嵌入 |
| POST | `/api/agents/{name}/invoke` | 调用 Agent |
| GET | `/api/runs/{id}` | 运行状态 |
| POST | `/api/runs/{id}/resume` | 断点续跑 |
| POST | `/api/runs/{id}/cancel` | 取消 |
| GET | `/api/traces/{id}` | 轨迹 |
| GET | `/api/evals` | 评测报告 |
| POST | `/mcp` | MCP streamable HTTP |
| GET | `/.well-known/agent-card.json` | A2A 卡片 |
| GET | `/healthz` `/readyz` | 健康检查 |
| GET | `/metrics` | 指标（可选） |

## 附录 C · 术语

| 术语 | 含义 |
|---|---|
| Runtime | 内核 + 配置 + 注册表的运行时实例 |
| Component | 有 setup/dispose 生命周期的可插拔单元 |
| Pack | 领域包，提供一组能力与资源 |
| Span | 一次可观测操作（模型/工具/检索/图步） |
| Checkpoint | 图执行的状态快照，可恢复/回放 |
| Taint | 内容来源信任标记，决定能否驱动高风险动作 |
| RRF | Reciprocal Rank Fusion，多路召回融合 |
| MRTR | MCP 多轮往返请求（input_required → 重试） |
| pass^k | k 次全部成功的概率，衡量稳定性 |
| Null 实现 | 能力未启用时的占位，保证接口存在 |

## 附录 D · 参考

- MCP 规范 2026-07-28：<https://modelcontextprotocol.io/specification/2026-07-28/>
- A2A v1.0.1：<https://a2a-protocol.org/>
- OTel GenAI semconv：<https://opentelemetry.io/docs/specs/semconv/gen-ai/>
- Agent Skills：<https://agentskills.io/>
- 本仓基线：`docs/BASELINE_P0.md` … `docs/E2E_NEURAL.md`
- 组合治理：`allin` 仓 `docs/MEMORY.md`（铁律 0–5）

---

> **本计划书到此结束。**
> 下一步：review 本文件 → 拍板 §20 的 D1–D10 → 开 P0（骨架 PR）。
