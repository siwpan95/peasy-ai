# Changelog

本项目所有值得注意的变更都会记录在此文件中。

格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

> 说明：v1.0.0 之后、v2.2.0 之前的改动（去本地化、README 整理、.gitignore 补齐等）当时未记入本文件，此处据提交历史补记。
>
> 版本号的另一次说明见下：PyPI 首发（peasy-ai 1.0.0）**不继承**仓库内部版本号，
> 仓库此前同时存在 3.2.0（`__init__.py` / `ai/core.py` / `engine/core.py`）与
> 2.2.0（`config_loader.py` / `config/default.json` / CHANGELOG / tag v2.2.0）两套值，
> 首发时统一重置为 1.0.0，以 PyPI 发布序列为准。

## [1.16.0] - 2026-12-06（本地模型缓存台账 + Base 模型 plain 模式）

### 新增

- `models/cache.py`：纯标准库缓存发现模块，扫 HF（`<HF_HOME>/hub`）与
  ModelScope（`<MODELSCOPE_CACHE>/models`）双来源，逐快照输出 repo / 类型 /
  体积 / `.incomplete` 残留 / `ready`，不烤盘符。
- CLI `peasy-ai model cache [--json] [--ready-only] [--repo X]`（只读台账）。
- `hf_local` 配置新增 `repo`（缓存中 repo id，`model_dir` 为空时自动解析就绪快照）
  与 `prompt_mode`（`auto` / `chat` / `plain`）。

### 修正

- **Base 权重不得套 chat template**：本机缓存 `qwen/Qwen2.5-0.5B`（Base，但 tokenizer
  带 chat_template）实测套模板会把「1+1=几？」续写成一串新的出题（`2+2=几？…`）；
  `prompt_mode=plain` 只取最后一条 user 内容作续写前缀，同环境实测「1+1=」→
  `2，2+2=4，…`。README/模型指南此前「Instruct 即装即用」的口径按本条更正。
  〔本机 @SIWPAN 2026-12-06 时点实测，换机/换权重复测〕
- 探测器把 `*.incomplete` 残留计入不可就绪：本机 PDF-Extract-Kit-1.0 缓存
  〔@SIWPAN 时点〕16721MB / 43 个残留 → `ready=false`，不会被误判为可用。

### 测试

- 新增 `tests/test_model_cache.py`（11 项：双来源扫描 / 完整度 / repo 解析 /
  JSON 序列化 / CLI）与 `tests/test_hf_local.py` 的 `prompt_mode`/`repo` 用例；
  相关子集 35 passed + 1 skipped（本机 E:\Python314，禁用 hydra 插件自动加载）。

## [1.15.0] - 2026-12-06（hf_local：本地 HF 权重 provider）

### 新增

- `models/providers/hf_local.py`：`hf_local` provider，直接加载 HuggingFace 格式本地模型目录
  （`config.json` + `model.safetensors` + tokenizer），首发对准 ModelScope 下载的
  Qwen2.5-0.5B-Instruct 快照。
  - `transformers`/`torch` 为**可选依赖**（`pip install 'peasy-ai[hf]'`）：缺失时
    `available()` 仍按目录有效性判定，`chat()` 报 `ProviderError` 并给出安装提示，
    不影响核心零依赖运行；
  - `model_dir` 走配置 `models.providers.*.model_dir` 或环境变量 `PEASY_HF_MODEL_DIR`，不烤盘符；
  - 对话走 `apply_chat_template`（Instruct 模型生效，裸底座退化逐行拼接）；流式优先
    `TextIteratorStreamer`，旧版 transformers 退化为单段伪流式；支持 `temperature`/`top_p`/
    `max_tokens`/`seed`/`stop`（stop 串后处理截断）；
  - 能力面如实上报：tools / json_schema / embeddings / rerank 均 False，embed 与 rerank
    调用即拒。
- `pyproject.toml` 新增 extra `[hf]`（transformers + torch，体积大不并入 `[all]`）。
- `quality.tokenizer.HFTokenizer` 实测可直接加载 Qwen2.5-0.5B-Instruct 的
  `tokenizer.json`（vocab 151643，编解码回环通过），零改动复用 1.14.x 的 HF 词表实现。

### 影响

本地推理不再只能走 ollama（进程外）/ openai_compat（要起服务）：小模型（0.5B 级）
可由运行时进程内直接吃 HF 权重目录，配合 ModelScope/HuggingFace 缓存即装即用。
新增 18 项测试（注册 / 配置 / 目录有效性 / 缺依赖降级 / stop 截断 / dtype 参数回退），
全量以现场复跑为准。

### 实测（2026-12-06 @SIWPAN，本机 Python 3.14 + torch 2.13.0+cu126 + transformers 5.15.1）

- Qwen2.5-0.5B-Instruct（ModelScope 快照）`chat` 与流式均通过（GPU）；
- transformers 5.x 弃用 `torch_dtype`（改 `dtype`）：`_from_pretrained` 先按 `dtype` 调、
  `TypeError` 回退 `torch_dtype`，两端版本兼容，零弃用警告；
- 注意：transformers 5.x 的 Qwen2 import 链路需要 `torchvision.io`——本机 torchvision
  被降级到 0.2.0 时加载直接炸（已恢复 0.28.0+cu126）。

## [1.14.1] - 2026-12-05（added_tokens 纳入 HF 词表）

### 修复

- `HFTokenizer.load` 把 `added_tokens` 一并纳入 tokens 表：`<|endoftext|>` = 151643
  不在 `model.vocab`（0..151642）里，此前 `decode(ids)` 一旦遇到它就 `IndexError`。
- `decode` 跳过特殊 token（`<|...|>`）与越界 id：它们参与训练但不出现在文本里。

### 影响

不加这条，训练完在收尾采样时崩 —— 实测跑满 10 分钟、checkpoint 已存，
但采样那一步 `IndexError: list index out of range`，等于结果拿不出来。
「贵的那一步和便宜的那一步要分开」这条也写进了调用方的注释：
采样现在是独立脚本（`tools/sample_lm.py`），不再挂在训练尾部。

测试 483 passed（新增 1 条覆盖 added_tokens 与越界 id 的 decode）。

## [1.14.0] - 2026-12-05（tokenizer 支持 HuggingFace 格式）

### 新增

- `kind="hf"`：读 HuggingFace `tokenizer.json`（`model.vocab` + `model.merges`），
  做 GPT-2 字节 BPE。零三方依赖 —— 切词只需两张表，不值得为它引带 Rust 扩展的 `tokenizers`。
- `HFTokenizer.decode(ids)`：字节级还原，与 `encode` 成对。

### 为什么

`kind="hf"` 此前是占位：`KINDS` 里有它，`load_tokenizer` 却直接抛「需要插件」。
同时 `kind="file"` 是逐字符查表（`vocab.get(char, 0)`），对子词词表无意义 ——
151,936 个 token 里单字符只有 256 个，中文正文命中率 39.5%，其余全落到 id 0。

现在 `hf` 走真 BPE，与 ai-dacao 的 `paixu.textgen.tokenizer` 同算法：
同一份词表 + 同一段文本 → 同一串 id，由 ai-dacao 的 `tools/tokenizer_parity.py`
做跨仓一致性验证（10 条用例含空串/全角空格/换行/中英混排/Markdown 符号）。

### 实测压缩率（Qwen2-1.5B 词表，decode 均无损）

| 词表形态 | 中文 | 英文 | 真实正文 |
|---|---|---|---|
| GGUF 头部导出（无 merges） | 1.29 token/字 | 0.93 | — |
| HF 词表（151,387 条 merges） | 1.00 | 0.27 | 0.857 token/字 |

英文差 3.4 倍：没有 merges 的 BPE 会退化成字符级。

### 兼容

`char` / `file` / `custom` 行为不变；`hf` 从「抛错」变成「可用」，属向后兼容的功能补齐。

## [1.13.0] - 2026-12-05（候选模型可评估、后上线）

### Added

- **`train(..., promote="auto"|"never"|"force")`**：`never` 时只落 `versions/`、不动
  `current.pkl`，调用方可以先用**自己的**评测集量一次再决定晋级。默认 `auto` 保持旧行为
- **`model_store.load_version(root, version)`**：按版本号加载模型，不影响现役
- **`model_store.promote(root, version)`**：把指定版本切为现役，记录 `parent` 与 `promoted_at`
- **返回值新增 `active_version`**：与 `version`（训练产物）分开。不晋级时前者是现役、
  后者是候选，调用方不用再猜
- `save(..., promote=False)`：只写 `versions/` 与 pkl，不改 `meta.json`
  （`meta.json` 描述的是 current，改它会让 `load_current` 哈希校验失败）

### Fixed

- 同一秒内连续训练会撞版本号并覆盖前一个 pkl（`versions/peasy-<秒>.pkl`）→ 撞名时加序号

### Why

`train()` 原本的晋级判据是「不低于历史最优 `test_accuracy`」，而 test 来自同一份数据，
形成棘轮：历史最优越来越难超，模型会被永久冻结，且不晋级时**连候选 pkl 都不落盘**，
调用方没有「先评估、后上线」的机会。`promote=never` 解开了这一点：
评估交给有独立评测集的一方（如 ai-dacao 的金标），peasy 只负责训练与存取。

测试 480 passed（新增 1：`promote=never` 不动现役、`promote()` 能切换）。

## [1.12.0] - 2026-12-04（P9 第一批：插件发现）

### Added

- **插件发现** `easy_ai.plugins`：entry point 组 `easy_ai.plugins` + 本地目录（`plugins.paths`）；
  `discover()` 只读元数据**不 import**，`load()` 才执行
- **信任闸**：不在 `plugins.allow` 且未 `--trust` 的插件一律拒绝，并给出可操作提示；
  导入失败记录在 `PluginInfo.error`，不抛栈
- **CLI**：`plugin list|show|load`（`load` 会打印插件注册了哪些扩展点）
- **示例**：`examples/plugins/demo.py`（provider / guard / 注册行为）+ `docs/PLUGINS.md`
- 动态加载的本地插件会进 `sys.modules`，避免重复执行与相对导入失锚

### Docs

- `docs/PLUGINS.md`：发现 / 信任 / 四种扩展点 / 安全边界 / 自测
- PLAN §16.11 标注 P9 首批完成与剩余项（六篇 guide、API reference、性能基线、2.0.0）

### Tests

- 479 passed（新增 13：发现不 import / 信任闸 / allowlist / 导入失败 / 本地加载 /
  按文件名兜底 / CLI）

## [1.11.0] - 2026-12-04（P8：领域包收口）

### Added

- **包清单** `peasy.pack/v1`（`packs/manifest.py` + `schema/pack.schema.json`）：
  name / version / kind / entry / capabilities / requires；保留 1.x 的
  `api` / `provides` / `assets` / `evals` 兼容视图
- **包加载器** `packs/loader.py`：登记、导入 entry、调用 `setup(loader)`、
  `allow`/`deny` 名单、版本冲突检测；导入失败只记录不抛（`setup_error`）
- **内置包**：`packs/quality` / `packs/narrative` / `packs/trpg`（含 `paotuan` 子应用）；
  `Runtime` 启动时注册并载入，`context.resolve("packs", name)` 可取
- **质量统一入口** `packs.quality.review()`：规则门 → 模型 → 角色，
  无分类器时明确 `escalate`，不假装有判断

### Changed

- `easy_ai.engine.*` → `easy_ai.packs.narrative.*`；
  `easy_ai.trpg.*` → `easy_ai.packs.trpg.*`；
  `easy_ai.paotuan.*` → `easy_ai.packs.trpg.paotuan.*`；
  `easy_ai.ai.{neural,linear,features,calibration,model_store,decision,rules,backend}`
  → `easy_ai.packs.quality.*`
- `main.py` 的 `story` / `trpg` / `paotuan` 改走新路径，启动器路径同步
- `pyproject.toml` 的 package-data 键改为 `easy_ai.packs.trpg.paotuan`

### Compatibility

- 旧路径**全部保留别名**（复制同一批对象，非转发包装）：
  `is` 判断成立，1.x 的 pickle（类路径记为 `easy_ai.ai.neural.*`）仍能加载；
  用 ai-dacao 现役模型（1.9.0 产出）实测：加载成功、分类结果与升级前一致
- 别名至少保留到 2.0；删除前会先在 CHANGELOG 标注

### Tests

- 466 passed（新增 18：清单校验 / 加载器 / 第三方包注册 / allow-deny /
  别名同一性 / 旧 pickle 路径 / 骰子行为 / review 三态）

## [1.10.0] - 2026-12-04（P7：接口层）

### Added

- **HTTP 基座**：`http_api`（Router / App / 体积上限 / 鉴权 / 错误映射 / CORS），
  零依赖，基于 `http.server`；非回环地址且无 token 时**拒绝启动**
- **OpenAI 兼容**：`POST /v1/chat/completions`（含 SSE 流式）、`GET /v1/models`、
  `POST /v1/embeddings`；请求/响应按 OpenAI 形状映射，未知字段忽略
- **可续接流**：生成跑在独立线程、事件进 `StreamStore`，
  `GET /v1/streams/{id}` + `Last-Event-ID` 从断点续传；断开不影响生成
- **调试面板**：`/`（聊天 + 最近 trace），`server.web` 可关
- **CLI**：`serve [--host --port --token]`；打印监听地址、鉴权状态、路由数
- **配置**：`server.{token,max_body_bytes,cors,web,stream_ttl_s,stream_wait_s}`

### Changed

- `/v1/models` 只列已启用的 provider，避免客户端照着未启用模型调用后失败

### Tests

- 448 passed（新增 29：路由/鉴权/体积/超时/SSE 续接/OpenAI 映射/真实 socket）
- 额外验收：官方 `openai` SDK 指向本服务，`models.list` / `chat.completions.create` /
  `stream=True` 三条路径全部跑通（脚本 `.tmp` 内验证，未入库）

## [1.9.0] - 2026-12-04（P6：安全与评测）

### Added

- **输入护栏**：长度、零宽字符、直接/间接提示注入（10 条规则）；来源不是 user 时
  单条命中即拒；超长**拒绝而非静默截断**
- **输出护栏**：PII（身份证/银行卡/手机号/邮箱）与密钥（OpenAI/GitHub/PyPI/AWS/Bearer）
  遮盖；引用完整性检查；顺序固定为先脱敏后查引用
- **策略 DSL**：`guardrails.policy.rules`，条件为 tool/risk/min_risk/source/text_contains/tags，
  先命中先生效；规则是纯数据，可 review、可存配置
- **污点追踪**：`untrusted`/`injection`/`secret`/`pii` 四类标签按 sink 风险拦截
  （污点流入 exec/net/pay 直接拒）
- **审计链**：JSONL + 哈希链，`verify()` 能指出被改/被删的位置；进程重启后接着连
- **可观测**：span（OTel GenAI 属性子集）、jsonl/memory/null 导出、脱敏
  （键名命中即遮盖、内容默认只留长度）、metrics（p50/p95）、`check_traces` 字段体检
- **评测**：数据集加载/校验/切分、指标（准确率/混淆矩阵/P/R/F1/ECE）、
  两种 judge + 一致率与 kappa、harness 与三条门禁（min_accuracy / min_agreement / 回归跌幅）、
  Markdown 报告、回放重算
- **接线**：`Runtime` 注册 `guards:chain` 与按配置装配的 tracer；工具调用自动产生
  `execute_tool` span（含 tool.name / tool.risk / 耗时）
- **CLI**：`guard check`、`trace list|show|doctor`、`eval run|compare|report`
- **配置**：`guardrails.{policy,input,output}`、`evaluation.*`、`telemetry.max_value_chars`

### Fixed

- `eval run` 在没有模型时不再输出「准确率 0」的假结果，改为 `QUALITY_NO_MODEL` 并退出 1

### Tests

- 419 passed（新增 69：护栏 29 / 可观测 18 / 评测 22），含
  「间接注入来自文档也拦」「审计被改能被指出」「judge 一致率 <0.6 不可作门禁」
  「回归门挡住人为退化」「span 缺 OTel 字段被 doctor 抓到」

## [1.8.0] - 2026-12-04（质量契约 `peasy.quality.v1`）

### Added

- **契约层**：`easy_ai.quality` 六个方法（classify / route / review / select / train / manifest），
  `schema/quality.contract.json` 与代码同源，测试守着不漂移
- **进程内 facade**：`QualityService`，热路径；模型只加载一次；无模型时
  `classify` 抛 `QUALITY_NO_MODEL`，`route` 降级为 `escalate`，`review`/`select` 返回 `skipped`
- **stdio 桥接**：`open_client(transport="stdio")` + `peasy-ai quality serve`（JSON-RPC 2.0，一行一条）；
  客户端把 `error.data.code` 还原成同一异常类型，业务代码换 transport 不改
- **manifest**：`peasy.quality.manifest/v1`（版本/标签/数据集哈希/tokenizer spec/指标），
  不携带模型对象；模型仍由 peasy 侧加载
- **tokenizer spec**：`char` / `file`（逐行词表 + sha256 校验）/ `hf`、`custom`（需插件，缺失时报错）
- **CLI**：`quality contract|manifest|classify|route|review|select|train|serve`
- **配置**：`quality.{model_dir,accept_threshold,escalate_threshold,tokenizer,bridge.timeout_s}`

### Fixed

- `ai/neural.py`：`forward()` 之前**无条件**启用 dropout(0.1)，同一输入两次推理置信度不同
  （0.565 vs 0.516）。改为只有 `training=True` 才 dropout，训练路径显式传参。
  这是「跨进程结果必须一致」这条契约不变量逼出来的缺陷

### Docs

- `docs/CONTRACT-quality.md`：方法表、两条入口、三条不变量、ai-dacao 迁移前后对照
- `docs/adr/0001-ai-dacao-integration.md`：状态改为已采纳，补落地记录

### Tests

- 350 passed（新增 22 项：契约 / tokenizer / manifest / facade / 训练 / 桥接 / CLI），
  含真实 stdio 子进程与进程内结果逐字段比对



### Fixed

- `run` / `agent run` / `runs resume` 遇到 `PeasyError` 时输出 `[CODE] 消息` 并退出 1，
  不再把 Python 栈抛给用户（`features.graph=false` 时最明显）
- README 补齐编排开关说明：`features.graph` 与 `tools.enabled` / `mcp.enabled` 同为默认关闭

## [1.7.0] - 2026-12-04（P5：编排层）

### Added

- **状态图**：节点 / 边 / 条件边 / 步数与时间预算；逐步检查点，``resume`` 从下一步继续
- **检查点**：memory 与 json 两个后端（原子写、schema 版本校验），保留 P0 的
  ``put/get/list`` 契约（多步快照）与新增 ``save/load`` 语义
- **副作用台账**：有副作用节点执行前记 intent、成功后记 done；resume 见到 intent
  即跳过并标记 ``skipped_effects``，宁可少做一次也不重复做（至多一次，已注明窗口）
- **中断恢复**：``interrupt_before`` 停在指定节点，状态落盘后可续跑
- **工作流**：代码式 ``Workflow.add_step`` 与 JSON 式 ``tool/set/template`` 三种安全动作
  （不执行任意代码），支持模板渲染与逐步骤恢复
- **Agent**：``agent.json`` 声明式定义（name/description/instructions/model/tools/
  max_steps/script），``AgentRegistry`` 目录加载，规划器可注入（默认 ScriptedPlanner）
- **多智能体**：``Supervisor`` 关键词路由 + 串行链（上游输出以 ``upstream`` 传递）
  与并行执行
- **调度器**：可注入时钟的 ``tick`` 驱动，单任务失败不影响其它任务
- **A2A**：``AgentCard``（A2A v1.0 字段子集）、``A2AServer``（card 端点 + JSON-RPC
  ``message/send`` / ``tasks/get`` / ``tasks/cancel``）、``A2AClient``（发现 + 调用，
  复用 netguard 白名单与私网拦截）
- **CLI**：``run``、``agent list|show|run``、``runs list|show|resume|replay``
- **配置**：``orchestration.{max_steps,timeout_s,checkpoint}``、``agents.dir``、``a2a.*``
- **示例**：``examples/agents/calc.json``、``examples/workflows/demo.json``

### Tests

- 328 passed（新增 43 项：编排层 30 + A2A 13），含「副作用不重复」「中断-恢复-继续」
  「两 Agent 协作」「A2A 卡片真实 HTTP 可发现」

## [1.6.0] - 2026-12-04（P4：行动层）

### Added

- **工具契约与注册**：`Tool` / `ToolSpec` / `FunctionTool` / `@tool`；同一份 spec 可导出
  OpenAI function calling 与 MCP `inputSchema`；`ToolRegistry` 支持 allow/deny/风险/来源筛选
- **权限引擎**：风险五级（read/write/exec/net/pay，未知按最高级），按「风险黑名单 →
  名字黑名单 → 名字白名单 → 参数级检查 → 审批模式」顺序判定，默认拒绝
- **审批令牌**：HMAC-SHA256 签名，绑定工具名 + 参数摘要 + nonce + 过期时间；
  一次性核销，nonce 台账落盘，跨进程重放同样被拒
- **沙箱**：`PathSandbox` 收容路径（`..` / 绝对路径 / UNC / 盘符相对 / ADS / NUL /
  符号链接逃逸 / Windows 保留设备名），大小与二进制检查；`SubprocessSandbox`
  强制 list argv、清洗环境变量（丢 KEY/TOKEN/SECRET）、超时与输出截断
- **出网守卫**：只允许 http/https，域名白名单（支持 `*.x.com`），端口白名单，
  解析期拦截私网/回环/链路本地地址（含 `169.254.169.254`），重定向逐个复核
- **内置工具**：`time_now` / `math_eval`（AST 白名单，非 eval）/ `dice_roll` /
  `read_file`（沙箱内）/ `http_get`（白名单）
- **MCP**：JSON-RPC 2.0 编解码、stdio 与内存双工传输、客户端（握手 + 无状态两条路径）、
  服务端（`tools/call` 复用执行器，权限/审批/审计同样生效）、工具代理
- **CLI**：`tool list|schema|call|approve`、`mcp list|connect|serve`
- **配置**：`tools.{allow_hosts,allow_ports,allow_private_hosts,approval,min_risk}`、
  `mcp.{protocol_version,compat,servers}`、`runtime.data_dir`

### Security

- 四类攻击面均有拦截用例：路径穿越 / 代码与命令注入 / SSRF / 越权与审批重放；
  另有「不该误伤」的正向用例，避免「全拒绝也算通过」的假安全

### Tests

- 285 passed（新增 76 项：行动层 60 + MCP 16），含真实 stdio 子进程 MCP 往返与 CLI 审批端到端

## [1.5.0] - 2026-12-04（P3：知识层）

### Added

- **摄取与切块**：目录/文件读取（Markdown/TXT/JSON/CSV 等），标题优先切块 +
  固定窗口 + 重叠；chunk 带标题/来源/内容哈希，标题只取当前小节（避免文档标题污染全篇）
- **BM25**：纯 Python 倒排索引，增量删除；10k chunk 实测 p95 **18.65ms**
- **SQLite FTS5 后端**：标准库持久化，token 化后写入 FTS5，适合单机中等语料
- **混合检索**：RRF 融合 BM25/向量；`HashingEmbedder` + 内存向量索引（离线演示）
- **重排**：词法重排；预留 provider rerank
- **引用**：`format_citations` / `render_context` / `citation_coverage`
- **索引管理**：增量构建（内容哈希）、文档删除、manifest（来源哈希/文档哈希/chunk 数）
- **CLI**：`index build` / `search` / `context` / `stats` / `drop`
- 默认：`knowledge.index.backend=sqlite`、`retrieval.mode=bm25`、`features.rag=false`

### Tests

- 209 passed（新增 13 项：分词、切块、BM25 排序/删除/性能、RRF、引用覆盖、
  SQLite 持久化、增量重建、CLI、30 题金标回归）

### 基线

- 30 题夹具金标（`eval/kb/` 6 篇 + `eval/knowledge_gold.jsonl`）：
  Recall@5 **1.0** / MRR@5 **1.0** / Top-1 **1.0**。
  这是为验证链路而构造的小语料，不代表真实文档集的生产效果。

## [1.4.0] - 2026-12-04（P2：记忆层）

### Added

- **五层记忆**：工作（分区 + token 预算 + 压缩）、会话（包装现有 SessionManager）、
  情景（时间线/显著度）、语义（事实 + 有效期 + 冲突消解）、程序（技能）、画像（偏好）
- **两种存储后端**：`json`（原子写、零依赖）、`sqlite`（标准库、索引、可多进程读）；
  `memory.store.backend` / `memory.store.path` 配置切换
- **记忆管理器** `MemoryManager`：装配五层、统一 search/forget、统计、旧数据迁移
- **巩固** `Consolidator`：情景去重、语义置信度衰减（按 `decay_days`）
- **隐私** `Privacy`：导出、按条件删除、保留期、审计 JSONL（只记选择条件，不记正文）
- **CLI**：`memory list` / `search` / `stats` / `consolidate` / `export` /
  `forget`（需 `--yes`）/ `import-legacy`
- `Runtime` 注册 `memory/manager`；默认仍解析到 `NullMemory`（能力关闭）

### Changed

- 旧 `MemoryStore` JSON 迁移策略：问答与会话都按**情景记忆**保留；
  同一问题的多个候选回答不再被语义冲突消解误删

### Tests

- 196 passed（新增 12 项：JSON/SQLite 往返、语义有效期、工作记忆压缩、
  巩固去重/衰减、旧数据迁移、删除审计、CLI）

## [1.3.0] - 2026-12-04（P1：模型层）

### Added

- **四个 provider**：`mock`（离线确定性）、`local_tiny`（包装现有 AICore 规则/记忆/
  马尔科夫链路）、`openai_compat`（stdlib HTTP + SSE，覆盖 OpenAI/DeepSeek/Qwen/
  vLLM/LM Studio）、`ollama`（原生 `/api/chat`、`/api/embed`、NDJSON 流式）
- **ModelRouter**：`manual` / `cost_first` / `quality_first` / `latency_first` /
  `round_robin`；回退链、熔断（失败阈值 + 冷却）、单轮 token 与单日成本预算
- **结构化输出**：原生 JSON Schema 优先，缺失时提示词 + 解析 + 一次修复环
- **工具调用归一化**：ToolSpec / OpenAI dict 互转、流式参数累积
- **用量计量**：token 估算、每千 token 成本、UsageMeter
- **CLI**：`model list` / `model probe` / `model chat`（支持 `--stream`）
- 配置新增 provider 单价、质量、延迟、上下文窗口等字段；`${env:}` / `${secret:}`
  在 provider 装配时解析

### Changed

- `Runtime` 注册全部 provider 类型与 `local-tiny` 别名
- `PeasyError` 支持按实例覆盖 `retryable`（HTTP 429/5xx 可重试，4xx 不可重试）
- 默认 provider 仍为 `local-tiny`，远程 provider 全部关闭

### Tests

- 184 passed（新增模型层 18 项：本地 HTTP 夹具覆盖对话/流式/嵌入/错误码、
  路由回退/预算/熔断、结构化修复环、工具调用累积、CLI）

## [1.2.0] - 2026-12-04（P0：内核骨架）

按 `PLAN.md` 启动 2.0 框架落地。本版**只加骨架，不改旧行为**。

### Added

- **12 层包骨架**：`kernel` / `models` / `nlu` / `knowledge` / `memory` /
  `reasoning` / `actions` / `orchestration` / `guardrails` / `evaluation` /
  `telemetry` / `interfaces` + `packs` / `compat`
- **12 个核心 Protocol**：Component / ModelProvider / Tool / MemoryStore /
  Retriever / IndexBackend / Guard / Planner / CheckpointStore / TraceExporter /
  Pack / Transport
- **内核设施**：泛型注册表、服务容器、事件总线、分层配置、特性开关、错误分类、
  生命周期（拓扑启动 + 失败回滚）、版本核对
- **配置 v2**：`schema/config.schema.json`；v1 配置自动迁移；环境变量覆盖
  `PEASY__SECTION__KEY`；`${env:}` / `${file:}` / `${secret:}` 密钥引用
- **CLI 骨架**：`doctor` / `init` / `config show|validate|explain|migrate` 可用；
  `run` / `agent` / `serve` / `tool` / `mcp` / `index` / `memory` / `eval` /
  `trace` / `plugin` / `model` / `quality` 注册为桩，退出码 2
- **新增测试**：内核契约、配置迁移、CLI 面、导入预算、API 快照、无盘符扫描

### Changed

- 包根改为惰性导入：`import easy_ai` 从 191ms 降到约 14ms
- 日志控制台输出改到 stderr，避免污染 `doctor --json` 与管道输出
- 版本号统一为 1.2.0（修掉 `__version__` 1.0.1 与 `pyproject` 1.1.0 的漂移）
- `AICore.VERSION` 同步为 1.2.0

### Compatibility

- `AICore` / `create` / `from_dict` / `ConfigLoader` / `MemoryStore` /
  `ResponsePipeline` / `SessionManager` / `IntentClassifier` 全部保持可用
- 旧 127 项测试路径不变

## [1.0.1] - 2026-10-21

《四境》纪录片项目压测反哺：`tests/smoke_easy_ai.py` 66/81 → 81/81，
仓库自带 unittest 127/127 保持全绿。

### Fixed

- **`paotuan` 子包 pip 安装后整体不可用（P0，打包级）**：`core/` `services/` `view/`
  及 `mirror_mvp.py` / `mirror_launcher.py` 共 12 个文件原使用顶层绝对导入
  （`from core.xxx import` / `from view import`），源码自举可跑但
  `import easy_ai.paotuan.core.scene_engine` 必然 `ModuleNotFoundError`。
  改为**双模导入**：优先相对导入（`from .core.xxx` / `from ..core.xxx`），
  `ImportError` 时回退顶层绝对导入——包内导入与 `main.py paotuan`
  的文件式自举加载（`spec_from_file_location`，无父包）两种模式同时可用
- **`AICore` 开关类方法不支持链式调用**：`set_safety` / `add_matcher` /
  `set_selection_strategy` / `enable_sessions` / `enable_intent` /
  `enable_stage` / `disable_stage` / `save` / `reload` / `load`
  原隐式返回 `None`，现统一返回 `self`
- **`AICore.import_memory()` 只收 JSON 字符串**：与 `export_memory()` 不对称，
  内存 roundtrip 备份不可用；现同时接受 dict 与 JSON 字符串
  （`import_state()` 同步支持）
- **`AICore.add_matcher()` 无法注册自定义匹配器**：原签名 `add_matcher(matcher)`
  不支持指定名称；现为 `add_matcher(name, matcher=None, **config)`，支持
  实例 / 类 / 工厂函数三种注册方式，鸭子类型对象（仅实现 `match()`）
  会自动补齐 `name` / `priority` / `min_confidence` / `can_process` 协议默认值
- **`AICore.remove_matcher()` 调用了不存在的方法**：`ResponsePipeline`
  没有 `remove_matcher`，调用即 `AttributeError`；已补齐实现
- **`AICore.get_pipeline_info()` 必然 AttributeError**：`ResponsePipeline`
  没有 `get_info()`（`AICore` 上有 `get_info` 而管道对象上没有，命名不统一）；
  已为管道补齐 `get_info()`，返回阶段开关 / 匹配器清单 / 选择策略 / 安全配置
- **`enable_intent()` 签名不统一**：原无参数，现为 `enable_intent(enabled=True)`，
  与 `enable_sessions()` / `enable_stage()` 一致，`False` 可关闭意图识别
- **`set_safety()` 传布尔触发裸 TypeError**：`len(True)` 炸出
  `object of type 'bool' has no len()`；现支持布尔快捷开关
  （保留现有关键词），非法类型给出明确 TypeError

### Changed

- `ResponsePipeline.add_matcher()` 排序键对缺失 `priority` 的匹配器
  回退默认值 50（直接调用管道 API 时更稳）

### Docs

- README「核心用法」补充属性/方法说明：`memory_count` / `cache_size` /
  `session_count` / `matchers_info` 为 `@property`（无括号访问），
  开关类方法返回 `self` 支持链式

## [1.0.0] - 2026-10-20（PyPI 首发：peasy-ai）

首次打包发布。仓库此前**没有任何打包文件**（无 `pyproject.toml` / `setup.py`），
本条目记录的是补上的"打包底座"。

### Added

- **`pyproject.toml`**：setuptools + **src 布局**，发行名 `peasy-ai`、导入名 `easy_ai`
  - 控制台入口 `peasy-ai`（等价 `python -m easy_ai`）
  - 包数据随包分发：`config/*.json`、`data/**/*.json`、`paotuan/` 子应用及其模组
  - 可选依赖分组：`[numpy]` `[jieba]` `[sklearn]` `[all]` `[dev]`；**核心零硬性依赖**
- **`src/easy_ai/__main__.py`**、**`src/easy_ai/paotuan/__init__.py`**（paotuan 为独立自举子应用，补 `__init__.py` 以便随包分发）

### Changed

- **命名空间重构**（沿用 zhuangtaiji 先例）：`ai/` `engine/` `trpg/` `ui/` `paotuan/`
  `config/` `data/` `__init__.py` `main.py` 全部移入 `src/easy_ai/`
  - 原因：顶层 `ai` `engine` `ui` `config` `data` `tools` 都是通用名，
    原样发布会污染 `site-packages`，且 PyPI 上 `easy-ai` / `easy_ai` / `easyai` 均已被他人占用
  - 改写 **61 处**绝对导入（`from ai.` → `from easy_ai.ai.` 等）
  - 删除包内 3 处 `sys.path` 自举（`main.py` / `trpg/adapter.py` / `trpg/trainer.py`），
    改由包机制保证；`trpg/paotuan_gui.py` 保留 paotuan 自身的自举（它不依赖 easy_ai）
  - `PROJECT_ROOT` 改为按 `__file__` 推导包目录，安装后即 `site-packages/easy_ai`
- **版本统一为 1.0.0**：`__init__.py` / `ai/core.py` / `engine/core.py` /
  `ai/config_loader.py` / `config/default.json` 五处
- **发行名定为 `peasy-ai`**（三次改名，每次都是被 PyPI 规则逼的）：
  - `easy-ai` / `easy_ai`：被 Khoa1468 的占位包（summary 就叫 "My Project Dont Touch"）占用；
    `easyai` 是 Zulko 的 EasyAI 博弈库 —— 三个都不可用
  - `easya1`：TestPyPI 干跑通过，但**正式 PyPI 拒收** ——
    `400 The name 'easya1' is too similar to an existing project`
  - 根因是 Warehouse 的 `ultranormalize_name` 比对规则：**`o/O→0`、`l/L` 与 `i/I→1`、
    去掉所有 `-_.`** 后再比。于是 `easya1` 与既有的 `easyai` 都折叠成 `easya1` ⇒ 撞名。
    ⇒ **TestPyPI 干跑不能替代正式校验**：两边的项目库不同，`easyai` 不在 TestPyPI 上，所以干跑放行了。
- README：改为 `pip install peasy-ai` + `import easy_ai`，挂 PyPI 徽章，
  目录结构更新为 src 布局，去掉已不存在的 `ai_core.py` 与 `<PATH>` 占位符
- `.gitignore`：补 `build/` `dist/` `*.egg-info/`

### Fixed

- **无 numpy 时 `create()` 直接崩溃**（既有缺陷，`_init_matchers` 对配置未列出的匹配器
  默认 `enabled=True`，构造 `NeuralMatcher` 抛 `ImportError` 并一路冒泡）
  → 匹配器构造缺可选依赖时改为**告警并跳过**，核心能力零依赖可用
- `tests/test_engine.py`、`tests/test_neural_matcher.py`、`tools/train_textcnn.py`、
  `tools/eval_rerank.py` 中指向根 `data/`、`config/` 的相对路径随目录迁移一并修正

### 验证

- `python -m pytest tests -q` → **127 passed**（与重构前 v2.2.0 基线完全一致）
- `python -m build` → sdist + wheel，`twine check` 双双 PASSED
- wheel 顶层**仅 `easy_ai`**（无通用名污染），97 个条目，中文文件名正常
- 干净 venv `pip install peasy-ai==1.0.0`（`pip list` 只有 peasy-ai，**零依赖**）后于中立目录复验：
  `__file__` 指向 site-packages、`create()` / `learn` / `respond` / 叙事引擎 / 掷骰 全通

### 发布记录

| 项 | 值 |
|---|---|
| PyPI | <https://pypi.org/project/peasy-ai/1.0.0/> |
| 产物 | `peasy_ai-1.0.0-py3-none-any.whl` + `peasy_ai-1.0.0.tar.gz` |
| 发行名 / 导入名 | `peasy-ai` / `easy_ai` |
| 控制台入口 | `peasy-ai`（等价 `python -m easy_ai`） |
| 上传时刻 | 2026-10-20 12:36 (+0800)，正式索引实装复核通过 |
| tag | `peasy-ai-v1.0.0` |

## [2.2.0] - 2026-10-15

学习型组件深化批次（P0 → P1 → P2 → 端到端 → 重排序 → 扩语料重评）。
主线思路：先把「尺子」立起来，再谈模型改进 —— 每一步都给出可复现的实测数字。

### Added

- **评估框架 `ai/eval/`**
  - `tokenize.py`：全项目唯一分词器（train/test 必须同源，否则 perplexity 不可比）
  - `corpus.py`：多源语料加载 + 按文档留出集划分（确定性、无泄漏）
  - `metrics.py`：perplexity / top-k / 均匀基线 / 相对增益 / 覆盖率 / OOV
- **马尔科夫链重写**（`ai/matchers/markov_chain.py`）
  - 平滑：add-k 与插值式 Kneser-Ney（延续概率替代原始频次）
  - UNK 折叠（`unk_cutoff`）与真·置信度（相对均匀基线的归一化增益）
  - 用户语料 / AI 语料分离建模，回复从 AI 侧链生成
  - 新增 `log_prob` / `top_k` / `perplexity` / `save` / `load`
- **真 TextCNN**（`ai/textcnn.py`，Kim 2014）：Embedding → 多尺度 Conv1D(2/3/4)
  → ReLU → Max-over-time pooling → Dropout → Dense+Softmax，手写前向与反向（仅 numpy）
  - 与马尔科夫链实现**同一套评估协议**，可在同一留出集上直接对照
  - 支持条件训练 `fit(conditions=...)`（P(回答|问题)），用于候选重排序
- **神经网络匹配器**（`ai/matchers/neural_matcher.py`）：离线训权重 + 运行期加载；
  支持 `mode=generate|rerank`，打分器可选 `cnn|jaccard|hybrid`
- **共用检索索引**（`ai/matchers/retrieval.py`）：字符 bigram 倒排索引
- **工具链**
  - `tools/fetch_corpus.py`：联网语料抓取（零三方依赖、限速、中文占比门槛）
  - `tools/eval_baseline.py` / `eval_corpus_ab.py` / `eval_textcnn.py` / `eval_rerank.py`
  - `tools/train_textcnn.py`：离线训练 + 权重导出（支持 `--full` / `--conditional`）
- **文档**：`docs/DEEPEN_P0.md`、`BASELINE_P0/P1/P2/P3.md`、`BASELINE_RERANK.md`、`E2E_NEURAL.md`

### Changed

- 语料从 4,249 → **108,647 token**（并入 `paotuan/` TRPG 模组 + 联网抓取）
- 马尔科夫匹配器默认改用项目内真实问答对（`corpus: "auto"`），不再只用规则库

### Fixed

- 伪置信度：`Jaccard(输入,生成文本)` → 相对均匀基线的归一化信息增益
- 语义错位：以用户输入续写冒充回复 → 用户/AI 语料分离后从 AI 侧链生成
- 死代码与性能炸弹：`_build_keyword_index` 空实现、O(状态×语料) 双重循环 → 倒排索引
- `fuzzy_matcher`：本机 jieba 缺 `lcut`，改为探测属性后降级（修好 4 个既有 failing test）
- TextCNN 训练过程中留出 perplexity 恒为 `exp(20)≈4.85e8`（`_trained` 置位过晚）
- 重排序用无条件模型打分导致失效（top-1 仅 5%）→ 改条件训练后升至 40%
- `top_k` 重复归一化 context 导致 O(n²·V)，扩语料后评估卡死 → 拆出 `_prob_norm` 内核

### 实测数据（详见各 BASELINE 文档）

| 项 | 结果 |
|---|---|
| 语料规模 | 7,950 → 108,647 token（13.7×） |
| 扩语料前 CNN vs 马尔科夫 top-1 | 43.95% vs 34.81%（**+9.14pp**） |
| 扩语料后 CNN vs 马尔科夫 top-1 | 38.26% vs 19.00%（**+19.25pp**） |
| 重排序（负采样判别 1 正 + 9 负） | 随机 0% / Jaccard 60% / CNN 条件似然 40% |
| 梯度检查 | 有限差分 vs 解析梯度，最大相对误差 ~1e-10 |
| 测试 | 127 passed |

### 已知限制（如实列出）

1. **自由生成仍由马尔科夫主导**：TextCNN 生成质量在小语料下不如「回放真实语料」，
   置信度口径（似然增益）天然偏爱记忆型模型；`neural` 默认 `enabled: false`。
2. **重排序上 CNN 不如朴素 Jaccard**（40% vs 60%），样本仅 20 条留出对，差异不足以定论。
3. **联网语料不入仓**（`.cache/` 已 gitignore），需 `python tools/fetch_corpus.py` 重建。
4. 本轮 TextCNN 仅训 3 epoch 做扩语料重评，+19.25pp 为**保守下界**。

## [2.1.0] - 未单独记入（补记）

- 文档去本地化：示例与说明中的绝对路径改为 `<PATH>` 占位符 / 按包自身位置推导
- README 首屏补仓库链接与许可声明

## [1.0.0] - 2026-08-27（仓库内部版本，与上方 PyPI 首发的 1.0.0 不是同一个）

> 本条是仓库**内部版本序列**的 1.0.0（2026-08-27）。PyPI 首发不继承该序列、另起 1.0.0，
> 见本文件顶部的 `[1.0.0] - 2026-10-20（PyPI 首发：peasy-ai）`。两者同名但含义不同，
> 不合并、不改写，保留原样以免伪造历史。

### Added

- 首个发行版：便携源码 zip（剔除 .venv/构建产物/输出物，依赖见 README）。
- 发布面：gitee [siwpan/easy-ai](https://gitee.com/siwpan/easy-ai) release `v1.0.0`（通用 AI 对话框架 v1.0.0）。
  ⚠️ 该仓库已于 2026-10-20 **删仓重建为 `siwpan/peasy-ai`**（按 bloodmusic 先例，不在旧仓上改名），
  此链接为改名前的历史地址，不再维护。
