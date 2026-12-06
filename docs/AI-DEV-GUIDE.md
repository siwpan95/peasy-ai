# AI 开发指南（easy_ai 框架开发手册）

> 面向：要在 peasy-ai（导入名 `easy_ai`）框架上开发 AI 能力的开发者。
> 配套：[MODEL-USAGE-GUIDE.md](MODEL-USAGE-GUIDE.md)（模型怎么用）、[ARCHITECTURE.md](ARCHITECTURE.md)（分层细节）、[PLAN.md](../../PLAN.md)（路线）。
> 本文命令均以仓根为工作目录；不烤盘符，路径一律相对仓根或环境变量。

## 0. 一句话定位

零硬编码、配置驱动的本地优先 AI 运行时：12 层内核 + 能力插件 + 领域包，
**新能力默认关闭，旧 API 全部保留**——在这两条纪律内做事，代码就不会跑偏。

## 1. 先选开发层次

| 你要做的事 | 走哪层 | 入口 |
|---|---|---|
| 在别的项目里嵌一个能对话/记忆/检索的 AI | 嵌入层 | `from easy_ai import AICore, create` |
| 换模型、接本地权重、调路由 | 模型层 | `models.providers.*` + config v2 |
| 加新工具 / 接 MCP | 行动层 | `actions/`，`context.register("tools", ...)` |
| 加 RAG / 知识库 | 知识层 | `knowledge/`，`peasy-ai index build` |
| 声明式 Agent / 多智能体 | 编排层 | `orchestration/`，`agent.json` |
| 加输出过滤 / PII / 审计 | 安全层 | `guardrails/` |
| 加领域专属能力 | 领域包 | `packs/` + `peasy.pack/v1` 清单 |

嵌入层最小可用三行：

```python
from easy_ai import create
ai = create()               # 零参数即起；行为全部来自配置
ai.learn("问", "答")
print(ai.respond("问"))
```

## 2. 配置纪律（先读这条再写代码）

- 一切行为来自 JSON 配置（config v2，`schema/config.schema.json` 与代码同源）；
- v1 配置自动迁移；环境变量 `PEASY__A__B` 可覆盖任意节点；
- **新能力默认关闭**：加开关时在 `features.*` 或对应节点的 `enabled` 上默认 `false`；
- **零硬编码**：路径、模型名、阈值一律进配置或环境变量，源码不出现盘符
  （`tests/test_no_abs_paths.py` 会扫描 src/ 与 schema/，出现即红）。

## 3. 加一个模型 provider（以 1.15.0 的 `hf_local` 为活例）

Provider 接口就五个方法 + 两个属性：

| 成员 | 要求 |
|---|---|
| `name` | 类型名，注册键一致 |
| `__init__(config: dict)` | 只解析配置，**不做重活**（重活在首次调用） |
| `available() -> bool` | 便宜判定（不做秒级 import/探测） |
| `capabilities() -> ModelCaps` | **如实上报**：做不到的能力写 False，不假装能跑 |
| `chat(ChatRequest) -> ChatResponse` | 主路径；失败抛 `ProviderError`（带可执行补救提示） |
| `stream(ChatRequest) -> Iterator[ChatDelta]` | 流式；做不了真流式就退化单段并如实 finish |
| `embed` / `rerank` | 不提供就抛 `ProviderError`，别返回空结果 |

注册两步 + 测试一步：

1. `models/providers/` 下新建模块，在 `providers/__init__.py` 的 `PROVIDERS` 注册；
2. 模块顶层**禁止 import 重依赖**（`import easy_ai` 有 6ms 预算，`tests/test_import_budget.py` 看着）；
   可选依赖放惰性路径，缺失时 `chat()` 报 `ProviderError` + 安装提示；
3. `tests/` 加测试：注册、配置解析、`available()`、缺依赖降级、纯逻辑函数。
   参照 `tests/test_hf_local.py`（16 项，覆盖全部降级分支，不依赖 transformers 安装）。

`hf_local` 的三条设计决定，抄作业前想清楚：

| 决定 | 为什么 |
|---|---|
| `available()` 只查目录有效性，不 import transformers | import 一次数秒，路由探测会被拖死 |
| 重依赖在 `_ensure_loaded()` 惰性加载 + 双检锁 | 首次 chat 才付出加载代价 |
| 能力面 tools/embeddings/rerank 全 False | 生成式底座做不了就报错，路由不会把嵌入请求错派过来 |

## 4. 各层扩展点速查

| 想扩展 | 注册位置 | 实现协议 | 默认开关 |
|---|---|---|---|
| 模型 | `context.register("models", ...)` | `ModelProvider` | `models.providers.*.enabled` |
| 工具 | `context.register("tools", ...)` | `Tool` | `tools.enabled` |
| 记忆后端 | `context.register("memory", ...)` | `MemoryStore` | 按 backend 配置 |
| 检索 / 索引 | `context.register("retrievers"/"index", ...)` | `Retriever` / `IndexBackend` | — |
| 护栏 | `context.register("guards", ...)` | `Guard` | `guardrails` 配置 |
| 规划器 | `context.register("planners", ...)` | `Planner` | `features.graph` |
| 检查点 | `context.register("stores", ...)` | `CheckpointStore` | `features.graph` |
| 导出器 | `context.register("exporters", ...)` | `TraceExporter` | `features.telemetry` |
| 领域包 | `easy_ai.packs.PackManifest` | `Pack` | `plugin_discovery` |
| 插件 | entry point 组 `easy_ai.plugins` 或本地目录 | — | 加载需信任（allowlist / `--trust`） |

依赖方向只向下；跨层调用走 `Context` 注册表与事件总线，不 import 具体实现。

## 5. 开发纪律（踩过的坑，别再踩）

1. **测试跟着能力走**：新功能无测试不合并；全量 `python -m pytest tests -q`（2026-12-06 实测 506 passed + 5 subtests，数字会漂，以现场为准）。
2. **可选依赖三件套**：try/except 导入、优雅降级、`AVAILABLE_*` / `ProviderError` 给出可执行提示——「可导入」≠「可运行」，缺依赖时不能让 `create()` 起不来。
3. **数字必须带时点**：README/文档里写实测数字要标「本机 @user + 日期」，换机复跑，别当通用结论。
4. **先契约后实现**：动 `peasy.quality.v1` 这类契约时，`schema/` 与代码同源一起改，桥接两端（进程内 facade 与 stdio）结果必须逐字段一致。
5. **旧 API 不破坏**：新路径上线旧路径留别名（`compat/`），老 pickle 必须还能加载。
