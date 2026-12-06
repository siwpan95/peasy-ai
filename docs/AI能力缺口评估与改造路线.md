# AI能力缺口评估与改造路线

## 摘要

结论一句话：两仓不是「差一点模型」，而是**卡在 L3 顶部、L4 门口的接线层**——工程骨架（契约、工具权限、MCP/A2A、检索、记忆、状态图、可观测）已到生产级，但默认执行路径里没有语言模型在决策。默认 `/v1/chat/completions` 走的是 `ResponsePipeline` 六段规则流水线（正则/模糊/Markov/检索/兜底），`Agent` 走 `ScriptedPlanner`，`SingleStepPlanner.plan()` 恒返回一条 `respond`，判官只有子串与关键词计数（仓内实测，2026-12 快照）。真 LLM 通道确实存在且能真生成、真 tool_call、真 embed/rerank（`ModelRouter`、`openai_compat`、`hf_local`），但默认关闭且未接进主链路——缺的是「接线 + 闭环」，不是「从零造模型」。

量化：以口径 A（工程可落地 AI 系统）为主，当前稳定在 L3 顶部、L4 门口，**需跨 L4、L5、L6 共 3 个层级**（若只要求「能稳定完成开放域任务」这前六条，跨 L4→L5 两级即可）；闭环断在 5 处（生成核心未接线、规划非模型驱动、tool_call 无模型发起回路、记忆不进上下文、判官与回流无金标）。自研 LM 为 12.04M 参数 / 2.70M token，对照 3B–8B 本地指令模型参数差约 250–670 倍；按 Chinchilla 20:1，12M 档语料差约 89 倍、306M 档差约 2,470 倍（均为估算）。口径 B（自主目标、持续学习、世界模型）不是改造能补的，需范式与算力跃迁。

最短可验证路径：阶段 0 冻结非同源金标（人工 300 条标注 + 100 条偏好对）→ 阶段 1 把 `ModelRouter` 接进 `AICore.respond()` 与 `/v1/chat/completions`，用 BFCL 风格用例验 tool_call 往返 → 阶段 2 用 ReAct 规划器替换 `ScriptedPlanner`，跑 20 个多步任务 pass^3 ≥ 80% → 阶段 3 接通 lineage 与反馈权重。前两阶段不改一行训练代码，2–4 周内可证伪。

## 一、口径定义与为什么这样定

「真正的 AI」必须先落到一个可证伪的判定标准上，否则讨论会滑向哲学。两仓的自我定位是明确的：《AI-DACAO-NORTH-STAR.md》写「这是一个训练 AI 的项目，写书是它的种子生产环节，不是目的」，三层结构为 peasy-ai（训练与评估）← methods（约束/过滤器）← write（真实作品锚点）；peasy-ai 的 README 则写「通用 AI 对话框架 + 本地 AI 运行时」，12 层内核。也就是说，两仓要交付的是**能稳定完成开放域任务的工程系统**（写作助手 + 通用对话 + 数据飞轮），不是一个研究型 cognition 实验，更不是宣称自主意识的 AGI。因此主口径必须选口径 A。

### 口径 A（主口径）：工程可落地 AI 系统

判定为「是」需要同时满足七条，缺一即判「未达」：

1. 生成核心是 LLM（本地或远端均可），而非规则、马尔科夫链或模板拼接；
2. 具备指令遵循，能处理未见过的指令组合；
3. 工具调用由模型发起（model-emitted tool_call），执行结果回灌模型继续决策；
4. RAG 结果进入模型上下文并影响输出；
5. 多轮记忆被检索后参与生成，而非只做精确键命中；
6. 存在规划—行动—观察—反思闭环，失败可自我修正；
7. 有非同源（人工、独立标注）评测与数据回流闭环，且回流能实测改变指标。

这七条与 2025–2026 年主流 Agent 参考架构的定义一致：Agent 的分水岭不是「会思考」，而是建立「模型 → 动作 → 环境 → 观察 → 模型」的 while 循环，真正负责「继续运行」的是模型外面的程序[citation:1]。ReAct 把推理轨迹与动作交错，Plan-and-Execute 先拆解再执行，Reflexion 用独立批评者把反馈注入上下文重跑；LangGraph 把子 agent 实现为嵌套状态图，OpenAI Agents SDK 支持 handoff 与「agent as tool」，MCP 管工具接入、A2A 管 agent 间通信[citation:2][citation:3]。两仓在 harness 侧（状态图、检查点、权限、MCP、A2A卡片）已经对齐这套架构的「控制平面」，缺的是循环中心的那个模型。

### 口径 B（参照口径）：自主智能体 / AGI 方向

自主设定与分解目标、跨领域泛化、从反馈持续学习并迁移、世界模型与因果推理。2025 年的自进化智能体综述把它拆成「演化什么（模型/记忆/工具/工作流/提示）、何时演化、如何演化、在哪演化」，并明确自进化的前提是先有一个能被反馈驱动的 LLM 中心系统[citation:4]。两仓当前在这条口径上没有任何实现（全仓无自主目标、无世界模型、无持续学习），且这不是接一根线能解决的。本报告对它只做量级对照，不列入改造路线。

### 为什么不用「有没有大模型」当判据

因为那会得出错误答案。`hf_local.py:249` 真调 `transformers.generate()`，`openai_compat.py:123` 真解析 `tool_calls` 与 SSE，`ModelRouter`（`router.py:112`）有策略路由、熔断、预算与用量计量。说「两仓完全没有大模型」是事实错误，也会误导改造方向——真正的问题是这些能力躺在旁路，默认请求根本不走它们。判据必须是「默认执行路径上是谁在决策」。

## 二、两仓现状速写

两仓合计约 9 万行 Python、574 个 py 文件（ai-dacao 299 / peasy-ai 275），但 import 画像显示 torch 仅 11 处（ai-dacao）、8 处（peasy-ai），主体是标准库工程代码、契约、CLI 与文档（仓内实测，2026-12 快照）。这个比例本身就是结论：这是一个**优秀的 AI 系统外壳**，不是一个模型项目。

### ai-dacao：内容是种子，判官是核心

定位是「训练 AI 的综合工程」，write（内容）/ paixu（引擎）/ methods（方法论）分层。`agent.contract.yml` 自认 role 为「内容质量路由/流水线」，并明确 forbids「会话总控 / govrule DSL 解释权 /外部仓库状态管理」——它从设计上就不打算做对话大脑。`main.py:195-238` 的 11 个子命令（status/check/generate/trace/pipeline/audit/feedback/eval/ledger/route/bench）里没有聊天入口，`route` 是给一段已有文本判 good/bad。它的「AI」实质是判别式质量门：`QualityService.classify/route/review/select/train/manifest`（`adapters/quality_inproc.py:12-46`），训练器是纯 numpy SGD（`QUALITY-MODEL-STATUS.md:20`）。自研 LM 是另一条独立链路，被明确标注为 smoke。

### peasy-ai：十二层内核，默认全 Null

`kernel/runtime.py:19` 写着「默认什么都不启用：所有能力注册为 Null 实现，行为与 1.x 一致」，`_register_builtins()`（`:45-96`）注册的是 `NullProvider / NullMemory / NullIndex / NullRetriever / AllowAllGuard / DenyTool / NullExporter / SingleStepPlanner`。`docs/ARCHITECTURE.md:46` 自己承认「P0 尚未接线路由；旧路径仍走 ResponsePipeline 的 6 阶段」，`:75-78` 声明所有 `features.*` 默认 false。这份自我披露与代码完全一致，是本项目最可信的部分。

表1：两仓的「真能力」与「脚手架」分布不同，但都停在决策层之前

| 维度 | ai-dacao | peasy-ai |
|---|---|---|
| 定位 | 训练+质量路由+写作种子 | 通用对话框架+本地运行时 |
| 默认生成 | 无生成，只判别与路由 | 六段规则流水线 |
| 真 LLM | 外部适配器（MacBERT/RaNER） | ModelRouter 三 provider 真可用 |
| 强项 | 可复现训练链路、诚实负结果 | 契约/权限/MCP/状态图/可观测 |
| 主要缺口 | 判官无区分度、生成域不连续 | LLM 未接主链路、规划非模型驱动 |

从表里读出的结论是：两仓的缺口互补而非重复。peasy-ai 缺「模型在环」，ai-dacao 缺「可信的信号源」。所以最短路径不是先训模型，而是先把 peasy 的模型接进 peasy 的循环，再用 ai-dacao 的金标去校准 peasy 的判官。

## 三、逐代码证据

以下全部为仓内实测（2026-12 时点快照），路径相对各自仓库根目录；行号已与源码复核。

### 默认对话链路：六段规则，无生成模型

`src/easy_ai/ai/core.py:118-163` `AICore.respond()` 不做任何生成，直接 `return self.pipeline.process(...)`。`src/easy_ai/ai/pipeline.py:135-189` `ResponsePipeline.process()` 的顺序是：空输入检查 → `_check_safety()` 关键词子串过滤 → 专用响应器（时间/数学）→ `memory.get(text)` 精确键相等匹配 → `_competitive_match()`（`:222-262`，各 matcher 置信度竞争）→ `fallback_response()`。匹配器来自 `MATCHER_REGISTRY`（`:85-106`，`pipeline.py:94` 处遍历注册项），默认启用 regex / fuzzy / markov / neural(TextCNN) / retrieval——全部是检索、规则、n-gram 或小分类器。

`docs/E2E_NEURAL.md:43-78` 记录了关键实测：自由生成时 Neural 置信度 0.10–0.16，恒输给 Markov 的 0.75，因此 neural 默认 `enabled: false`，TextCNN 被重新定位为打分器/重排序器而非生成器。这是一条「实测证伪」状态的结论，不是未验证的设计。

`src/easy_ai/models/providers/local_tiny.py:22-30` 声明 `ModelCaps(tools=False, json_schema=False, embeddings=False, rerank=False)`；`:46-55` `chat()` 只取最后一条 user message 喂给 `AICore.respond()`，丢弃 system、多轮历史与 tools 字段。这意味着即使走 OpenAI 兼容端点，拿到的仍是规则引擎输出，且多轮上下文在协议层就被扔掉了。

`src/easy_ai/interfaces/openai_api.py:3-7` 自述「不做语义加工」，只做协议形状翻译。所以「有 `/v1/chat/completions`」不等于「有 LLM 对话」。

### 推理与理解层：显式占位，非隐藏缺陷

`src/easy_ai/reasoning/__init__.py:24-25` `SingleStepPlanner.plan()` 恒返回 `[PlanStep(action="respond", reason="单步：直接生成回复")]`；文件头 `:3` 写明「P0 只提供单步规划器；ReAct / Plan-Execute 在 P5 接入编排后落地」。状态：接口留好、实现为常量。

`src/easy_ai/nlu/__init__.py:1-4` 写明「intent / slots / rewrite 在 P2 之后逐步接入」；`:43-53` `detect_language()` 按汉字/拉丁字母数量比判 zh/en。对模型驱动的 agent 而言这不算阻塞（LLM 自己能做 NLU），但对「零模型降级路径」是实打实的能力上限。

`src/easy_ai/evaluation/judge.py:7-8` 的注释很值得保留：「模型 judge 留出 `CallableJudge` 接口，但不在这里接模型……避免先造一个没人校准的裁判」。实际只有 `ContainsJudge`（子串）与 `KeywordJudge`（正负关键词计数）。这个克制是对的，但代价是现阶段任何「评测通过」都只证明格式合规。

### Agent 编排：执行链完整，智能性为零

`src/easy_ai/orchestration/agents.py:6-8` 模块注释直言「默认 `ScriptedPlanner`（按 spec.script 执行）……模型驱动规划器依赖工具调用协议，放在 P6 与评测一起做，避免现在造一个没有回归门的『伪智能』」。`ScriptedPlanner.__call__()`（`:156-175`）按 `spec.script` 顺序吐动作，脚本耗尽即输出 `final`（取最后一条 observation 文本或 `[name] task`）。`build_graph()`（`:250-257`）只有 `plan → act →（act 条件回 plan / END）` 两个节点。

这里要分清两件事：**工程可靠性真实**（检查点、副作用台账、resume 语义、哈希链审计见 `docs/ARCHITECTURE.md:123-137`），**智能性为零**（动作序列由 YAML 写死）。换句话说，现在的 Agent 是一个可恢复、可审计的工作流引擎，不是 agent。业界对 agent 的最低定义是模型在循环内决定下一个动作并读观察结果继续[citation:1]，脚本 planner 不满足这一条。

### 内核接线：十二层是装配脚手架

`kernel/runtime.py:45-96` 的 `_register_builtins()` 把每层默认实现注册为 Null；`docs/ARCHITECTURE.md:32-46` 给出的「目标形态」请求链是输入护栏 → 路由 → 快速路径/RAG/Agent → 上下文构建 → provider → 输出护栏 → 记忆写入，同节又写明「P0 尚未接线路由」；`:154-166` 描述 OpenAI API 链为鉴权 → 体积上限 → 输入护栏 → ModelRouter → 输出护栏 → SSE。后者是**文档计划**，前者是**代码事实**，两者之间的差距就是本报告 P0-3 的内容。不能把「12 层内核已落地」「P0–P8 完成」读成能力已上线——落地的是包结构与 Protocol，不是数据流。

### 真 LLM 通道：存在、可用、默认旁路

这是最容易被误判的一节，逐条列清状态。

`src/easy_ai/models/router.py:112-330` `ModelRouter`：provider 装配、`manual/cost_first/quality_first/latency_first/round_robin` 策略、按 `tools/json_schema/streaming/embeddings/context_window` 能力筛选、失败回退、`CircuitBreaker` 熔断、`Budget` 单轮 token 与单日成本上限、`UsageMeter`。状态：**已实现，工程质量高，但默认不被 `AICore`/`Agent`/判官调用**。

`src/easy_ai/models/providers/openai_compat.py:48-56` 声明 `ModelCaps(tools=True, json_schema=True, streaming=True, embeddings=True)`；`:123-153` `chat()` 真解析 `tool_calls`、SSE `stream()`、`embed()`，纯标准库 urllib，可对接 OpenAI / DeepSeek / Qwen / vLLM / Ollama。状态：**已实现，是打通 model-emitted tool_call 的最短路径**。

`src/easy_ai/models/providers/hf_local.py:249-277` `chat()` 真调 `transformers.generate()`；`:354-372` `embed()`（Qwen3-Embedding last-token 池化 + L2 归一）；`:382-419` `rerank()`（yes/no logits 打分）。但 `:115-126` `capabilities()` 对 chat 模式如实上报 `tools=False, json_schema=False`，`MODEL-USAGE-GUIDE.md:118-126` 也写明「工具调用不提供」「0.5B 级别……别跟远端大模型比文采」。状态：**已实现但能力自报受限**，本地小模型适合做分类/重排/嵌入，不适合当 agent 大脑。

结论：缺口不在「能不能接 LLM」，而在「默认谁在决策」。把 `ModelRouter` 设为 `AICore.respond()` 的默认 provider，是整份路线里投入产出比最高的一处改动。

### 质量判官与自研 LM：判别器与玩具 LM 是两件事

`app/wiring.py:27-40` + `adapters/quality_inproc.py:12-46` 把质量能力接成 `QualityService` 六方法；`docs/INTERFACES-2026-12-06.md:123-152` 定义 `route()` 四个 action（reject / fast_accept / review / escalate），但规则信号只有四条（too_short / repeated_ngram / no_punctuation / flat_sentences）。实测「术语堆砌」不命中任何规则，只能靠模型，结果给 `review` 而非 `reject`——判官对「语法通顺但语义空转」给 92.8% 好评（`PIPELINE-GAPS.md:337-366`），`signal=weak`，prior 0.928、权重倍数仅 ×0.93–×1.08，「±8% 等于没调」。状态：**实测证伪（作为质量信号源）**。

自研 LM（`docs/STATUS-2026-12-05.md`、`docs/ABILITY-TRACK.md`）：语料 479 文件 / 2,704,080 token；词表由 Qwen2 全量 151,643 收缩到 3,305（`ABILITY-TRACK.md:216-224` 自认「对通用性是损失」）；最优档 6L/384d/12.04M 参数、ctx 512、10 epoch、val loss 3.876、47 token/s（无 KV cache）；306M 档 val 4.887 反而更差。`HANDOFF.md:143` 强制 `model_cli.py generate` 输出 `status=smoke / production_ready=false`，`:148` 写明「别把两个模型混成一个『AI』」。状态：**训练链路已实现且可复现；模型能力为 smoke，文档自述用途是「证明能跑」**。

外部适配器：`adapters/corrector_macbert.py`（MacBERT4CSC 等长替换）、`adapters/ner_raner.py`（金融域 RaNER）。`ENHANCEMENT-PLAN-2026-12-06.md:127-129`：C1 错字集 F1 0.833 通过；C2 小说域外 20 条 0/20，判定不入库；A3 CMTEB 外部自证、C3 常驻评测**未完成**；B2 QLoRA 微调 exit=0 但 `max_length 2048` 滤后仅 12 条有效样本，**不构成效果结论**。这四条是「实测证伪 / 未落地」，不是「已具备」。

### 数据飞轮：框架在，闭环断在五处

`AI-DACAO-NORTH-STAR.md:112-121` 自列 N1 lineage（seed_id/gen_version/filter_verdict 全缺）、N2 多样性未度量、N3 real:synthetic 比例未声明、N4 长度分布未匹配、N5 过滤器未接入生成管线。实测审计（`:57-68`）：291 条 / 24.4% 为 JSON 残渣脏样本；训练文件互为超集（4,091 行仅 1,543 唯一）；与 eval 完全相同 3 条（真泄漏）。清理后 v1 32 条 0.9375、v3 83 条 0.9398（+9.6pp），但同文档立刻自我质疑「别把 0.9398 当成『模型会评好文章』」，非同源金标 `gold.nonshared.jsonl`（40 条）**还没有 label**。

`QUALITY-MODEL-STATUS.md:59-63`：v3 good 与训练语料同源，真实泛化未知；「误杀率 ≤5%」站不住（recall_good 0.9333 → 6.7%）。`ABILITY-TRACK.md:28-51` 的 E1 负结果最有价值：四组数据**越多金标越差**（0.672→0.656→0.632→0.584），训练集 val 1.000 那组金标最低，结论是「加数据不是解法，收益来自判据设计与集成」。这与业界观察一致：模型崩塌只在丢弃原始数据、纯用生成数据迭代时必然发生，关键是筛选与保留原始人类数据，而非「用不用合成数据」[citation:5]；SynthLLM 类实验也显示合成数据约 3,000 亿 token 后收益趋平[citation:5]。

`PIPELINE-GAPS.md:13-31`：`select` 的 accept 原本无消费者，已补 `adopt`（幂等落点）与 `feedback`（`p_good≥0.8`、最多 5 条、按 sha 去重）；`:33-50` 生成域与内容库不连续——生成器词库是「打工人/凌晨三点的工位/需求变更群」，内容库是仙侠/克苏鲁小说，三种接法（写进正文、拿正文 rerank、喂回训练集）结论一致：「不是接线问题，是目标域不一致」。`FRAMEWORK-V3.md:603-647`：规则版 POS 在自挑 15 句 gold 上 0.954，真实目标域 UNK 40.2%、生成产物 46.5%，自评「域内 baseline + 跨域报警器，不是生产标注器」。

五处断点归纳为：金标无标签（无法证伪）、lineage 缺失（无法追溯）、判官无区分度（信号弱到无效）、生成域与内容域不一致（回流数据无用）、反馈仅取 top-5 且无负样本（无偏好对，做不了 DPO）。

### 评测：有框架，无外部锚点

仓内有指标、门禁、回放与 trace doctor，但 judge 仅子串/关键词，无 LLM-as-judge、无 Agent 基准、无人工非同源标注（`HANDOFF.md:77`）。这正好踩在业界已充分证实的坑上：LLM 裁判存在自我偏好（GPT-4o、DeepSeek-V3 成对比较时系统性偏爱自身输出，ArenaHard 上偏差幅度从 −38% 到 +90%）；10 个主流裁判对同一组答案的 Elo 标准差最高达 158.5 分；TrustJudge 测得 Llama-3.1-70B 上「打分—比较」不一致率 23.32%、传递性不一致 15.22%[citation:6][citation:7]。更根本的是，没有标签就只能测「裁判是否稳定」，测不出「裁判是否正确」；用流行病学 Rogan-Gladen 估计器在少量金标上校准敏感性与特异性后，才能把模型质量与裁判偏差分离[citation:6]。仓内 v3 0.9398 的问题不是数字低，而是它**没有校准集**，因而不是一个可解释的数字。

Agent 基准方面，τ-bench 用 pass^k 衡量「k 次独立运行全部成功」的可靠性（单次 75% 则 pass^3≈42%），BFCL V4（2025年11月）已从单工具调用扩展到整体性 agent 评估，SWE-bench Verified 通过率一年内从 40% 升到 80%，GAIA 从 2024 年 GPT-4 插件版 15%（人类 92%）升到 2025 年开源 Agent 80 分以上[citation:8][citation:9]。同时要警惕基准本身有漏洞：扩充 τ-bench 单元测试后「无操作」agent 竟能通过 38% 的任务，SWE-bench Lite 有 41% 的 agent 排名变动[citation:10]。所以本报告的验收判据一律用**自建金标 + pass^k**，不拿公开榜单分数当自证。

## 四、联网对照：八方向校准

### Agent 参考架构：两仓缺的是循环中心

2025–2026 的共识架构可归纳为七层（执行与沙箱、工具与接口、上下文、生命周期、可观测、验证评估、治理安全），MCP 管工具接入、A2A 管 agent 间通信、function calling 管结构化输入输出[citation:2]。Anthropic 的 agentic loop 规范是：组装提示（系统+工具 schema+记忆+历史）→ LLM 输出文本或 tool_call → 无 tool_call 则结束 → 校验参数、查权限、沙箱执行、捕获错误回灌 → 追加历史、接近窗口上限则压缩 → 回到第一步；终止条件分层为模型停、最大轮次、token 预算、护栏熔断、用户中断[citation:1][citation:3]。两仓在「工具执行、权限、审批令牌、沙箱、审计、状态图、检查点、MCP client/server、A2A 卡片」上已覆盖控制平面；缺的是第 2、3 步（模型输出动作、观察回灌）与「验证循环」。Anthropic 建议用规则测试、视觉反馈或独立评审 agent 做验证，并指出换用全新上下文的评审者偏见更少[citation:3]——这正是 ai-dacao 判官需要的改造方向（换非同源裁判，而非继续训同源判别器）。

### 对齐流水线与合成数据纪律

工业口径是 SFT（指令数据）→ 偏好数据（chosen/rejected）→ DPO 或 RLHF/RLAIF → 门禁评测；DPO 用简单二分类目标隐式优化与 PPO-RLHF 相同的 KL 约束目标，在 6B 级上至少与 PPO 相当，省掉奖励模型与在线采样[citation:11]。可验证奖励（RLVR、GRPO）与过程奖励是 2025 年主流增强项[citation:12]。对两仓的直接含义有三点。第一，当前 feedback 只存「好样本 + p_good」，没有 rejected，**结构上做不了 DPO**，必须先产出偏好对。第二，后训练不是「标注数据集生产」，而是围绕能力目标构建训练信号[citation:13]；12 条有效样本的 QLoRA 跑通不等于对齐。第三，合成数据必须配 lineage、去重、real:synthetic 配比声明与冻结 eval——仓内 N1/N3 与「训练 eval 完全相同 3 条」正是这条纪律的反面教材。

### 规模定律：12M / 2.7M 在什么位置

Kaplan（2020）给出 N_opt ∝ C^0.73，Chinchilla（2022）给出 N_opt ∝ C^0.50、最优约每参数 20 token；Chinchilla 70B/1.4T token 在等算力下全面超过 Gopher 280B/300B 与 GPT-3 175B/300B（MMLU 67.5%）[citation:14][citation:15]。2024 年 TMLR 的调和论文指出分歧部分源于参数计数口径（是否含 embedding，小模型里 embedding 可占三分之一）[citation:14]；2025 年 Roberts 等进一步显示最优 token/参数比随任务变化，推理类任务更吃数据[citation:15]。按 Chinchilla 20:1，12.04M 参数需约 2.4 亿 token，仓内 2.70M **差约 89 倍**；底稿按 306M 档算得「需 6.1B token、差约 2,470 倍」，两种口径都在下表列出。参数侧，本地可跑的指令模型通常 3B–8B（Qwen3-4B 级），相对 12.04M 约差 250–670 倍；相对 70B 级约差 5,800 倍（均为估算）。结论：自研 LM 在可预见的路线里只能承担「域内 n-gram 级续写、分类、蒸馏目标」，不能当生成核心。

### 记忆：存储层 ≠ 影响决策

Generative Agents 的关键不是存了多少，而是「检索（时近性+重要性+相关性）→ 把检索到的记忆送进 LLM 决定动作 → 反思生成高阶洞察 → 计划写回记忆流」的闭环；消融实验中完整架构 TrueSkill≈30，去掉反思≈27，去掉反思与计划≈25，均高于人类众包≈23[citation:16]。mem0 在 LoCoMo 上把每次查询 token 从约 26,031 降到 1,764、P95 延迟从 17.117s 降到 1.440s，但裁判分从 72.90% 降到 66.88%；LongMemEval 显示仅用提炼记忆 71.2%，同时检索原始片段+提炼事实达 86.1%[citation:17]。对 peasy 的含义：五层记忆（含巩固/遗忘/导出）已经是「存储层满分」，缺的是「检索结果进入 `ModelRouter` 的 messages 并改变输出」这一步；且应同时回灌原始片段与摘要，不要只喂摘要。

### 长文本一致性

LongWriter（2024）用 AgentWrite 把超长生成拆成子任务，使 8B/9B 模型产出 2 万词以上连贯文本；LongWriter-6k 为 6,000 条 SFT 样本、输出 2k–32k 字，配合打包训练与损失加权，再用 DPO 提升长度控制；2026年7月发布 LongWriter-V 与 MMLongBench-Write[citation:18]。仓内自研 LM `ctx 512`（约 380 汉字）与这套方法差 1–2 个数量级上下文；但**接了 32K 上下文的外部 LLM + 分层大纲生成（先纲后段、段间 carry-over 摘要）就能在阶段 1–2 解决**，不必等自研模型长大。这是「接线优先于训练」的又一例证。

### 本地推理运行时能力矩阵

Ollama 是包装层，胜在开箱即用与 CPU/低显存可跑；llama.cpp 支持权重卸载到内存，但不支持张量并行、多 agent 互调时排队严重；vLLM 用连续批处理与 PagedAttention 管理 KV Cache，Red Hat 2026年6月实测 Llama 3.1 8B/单张 H200、并发 1 时与 llama.cpp 出词速度相当，并发 64 时总吞吐约为 llama.cpp 的 44 倍且首 token 延迟基本持平；HF transformers 是训练/研究事实标准，`hf_local.py` 即基于此[citation:19]。对 peasy 五 provider 的建议：`openai_compat` 对 vLLM/SGLang/Ollama 的 OpenAI 端点统一走 HTTP（已具备），`hf_local` 保留给 embed/rerank/小分类，不要把 0.5B chat 当 agent 大脑（其 `tools=False` 是自报事实）。

### 中文写作质量自动评测的已知困难（核实仓内引用）

MIRAGE **属实**：南开大学团队（通讯作者郭春乐）工作，由 17 个强模型联合命题，现有检测器准确率从简单数据集约 90% 骤降至约 60%，用 DDL 训练的检测器仍保持 85% 以上，相对 DetectGPT 提升 71.62%、相对 Binoculars 提升 68.03%[citation:20]。这支持仓内「难集 60% 是常态」的判断，但要注意 MIRAGE 评的是**机器文本检测**，不是**写作质量评分**，两者不能混用为「写作判官不可能准」的论据。RocketEval、Select-then-Route、DetectRL-ZH 三个名字在本报告可核验的公开资料中**无法确认**其出处与结论，仓内若据此下过结论，应降级为「待核引用」，不得作为验收依据。可确认的替代证据是 LLM 裁判的自我偏好与不一致率数据[citation:6][citation:7]，足以支撑「判官必须非同源 + 金标校准」这一改造要求。

## 五、能力矩阵与缺口清单

先把状态词用严格：已实现 = 代码路径默认可达且实测通过；接口留好但默认关闭 = 有 Protocol/类但默认 Null 或需手动 enable；文档计划但未落地 = 只在 docs 描述；实测证伪 = 有实测数据表明不成立。

表2：口径 A 七项判据的当前状态（仓内实测，2026-12 快照）

| 判据 | 状态 | 关键证据 |
|---|---|---|
| LLM 为生成核心 | 接口留好但默认关闭 | `AICore.respond`→六段规则 |
| 指令遵循 | 未具备 | 无 SFT/DPO，规则匹配 |
| 模型发起 tool_call | 接口留好但默认关闭 | `openai_compat` 能解析，无回灌环 |
| RAG 进上下文 | 文档计划未落地 | `NullIndex/NullRetriever` 默认 |
| 记忆参与决策 | 接口留好但默认关闭 | `memory.get` 精确键相等 |
| 规划-行动-观察-反思 | 实测证伪（脚本） | `ScriptedPlanner` / 单步恒返回 |
| 非同源评测+回流 | 未具备 | 金标 40 条无 label，feedback 无负样本 |

七项里零项「已实现」看似残酷，但六项是接线问题、一项（评测）是标注问题，没有一项需要重训基座。这就是「距离不远但必须动手术」的准确含义。

### P0：不做就白训、白改

P0-1 非同源金标人工标注。现状证据：`gold.nonshared.jsonl` 40 条无 label；v3 0.9398 同源且未校准。差距：没有任何能证伪判官的真值。最小动作：双人独立标注 300 条（目标域小说片段 + 生成产物 + 对抗样本各 100），报告 Cohen's κ，分歧第三人裁决；同时标 100 条偏好对（chosen/rejected）供 DPO。验收判据：κ ≥ 0.7；判官在金标上敏感性/特异性均 ≥ 0.85，并用 Rogan-Gladen 校正后报告 95% CI；误杀率（good 被判 reject）≤ 5%。前置依赖：无，可第一天启动，是其他所有 P0 的前置。

P0-2 lineage 与数据配比。现状证据：N1 全缺 seed_id/gen_version/filter_verdict；4,091 行仅 1,543 唯一；与 eval 完全相同 3 条。差距：无法回答「这条样本谁生的、过了哪版过滤器、有没有进 eval」。最小动作：每条样本强制字段 `{sha256, seed_id, gen_model, gen_version, filter_verdicts[], split}`，构建时做 MinHash 去重 + 与冻结 eval 的 8-gram 重叠检查（阈值 0）。验收判据：随机抽 100 条 lineage 完整率 100%；train∩eval 精确重复 = 0、8-gram 重叠 < 1%；`real:synthetic` 比例写入 manifest 且合成占比有上限（建议 ≤ 50%，保留全部原始人类数据）。前置依赖：P0-1 的冻结 eval 集。

P0-3 把 ModelRouter 接进主链路。现状证据：`router.py:112` 完整可用，`ARCHITECTURE.md:46` 自认未接线，`local_tiny.py:46` 丢历史与 tools。差距：默认 `/v1/chat/completions` 与 `AICore.respond()` 返回规则输出。最小动作：新增 `LLMBackedResponder` 实现现有 Responder 协议，在 `AICore.respond()` 前段按 `features.llm_primary=true` 走 `ModelRouter.chat()`，规则流水线降为 fallback 与离线降级；`openai_api.py` 透传 messages/tools，不再截断。验收判据：同一批 50 条未见指令，LLM 路径人工合格率 ≥ 80% 且规则路径 ≤ 30%（证明不是同一东西换皮）；关掉 provider 后自动回落规则且 `trace` 里标注 `degraded=true`；契约 smoke（`tools/contract_smoke.py`）与 span 坐标断言全绿。前置依赖：一个可达的 OpenAI 兼容端点（vLLM/Ollama/远端均可）与 `Budget` 上限配置。

P0-4 判官区分度。现状证据：`signal=weak`，×0.93–×1.08，语义空转给 92.8%。差距：判官不能把好文章和空转分开，反馈权重等于噪声。最小动作：判官换成「非同源 LLM-as-judge（与生成模型不同厂商）+ 规则硬门禁 + 金标校准层」三件套，`CallableJudge`（`judge.py:7`）就是现成插槽；先只做 `review/escalate` 两档，不自动 reject。验收判据：在 P0-1 金标上 AUC ≥ 0.85，且対「术语堆砌/语义空转」对抗集召回 ≥ 0.8；裁判换模型后排名 Spearman ≥ 0.7（否则判为不可用）。前置依赖：P0-1。

P0-5 评测诚实化与外部自证。现状证据：A3 CMTEB、C3 常驻评测未完成；无 Agent 基准。差距：所有数字都是自报。最小动作：冻结 `eval_frozen_v1`，CI 必跑；补 τ-bench 风格自建多轮工具任务 20 条与 BFCL 风格单轮 tool_call 50 条；A3 用 CMTEB 跑通并存档为**外部基线**而非卖点。验收判据：每次 PR 输出 pass^1 与 pass^3、置信区间；任何指标提升 < CI 宽度视为无变化；外部基准分数与仓内分数分表呈现、不混算。前置依赖：P0-3（否则测的是规则引擎）。

### P1：决定能不能叫 Agent

P1-1 模型驱动规划器与 tool_call 闭环。现状证据：`ScriptedPlanner`、`SingleStepPlanner` 恒返回。差距：无「模型输出动作→执行→观察回灌→再决策」。最小动作：实现 `ModelPlanner` 调 `ModelRouter.chat(tools=registry.schemas())`，把 `tool_calls` 转成现有 `Action`，observation 以 `role=tool` 追加；复用 `build_graph()` 的状态图与检查点，只在 `plan` 节点换实现；加最大轮次（建议 8）与 `CircuitBreaker`。验收判据：20 个多步任务（含 1 个故意失败需重试）pass^3 ≥ 80%，失败重试成功率 ≥ 90%；每步可在 `trace` 中看到模型原始 tool_call 与权限决策。前置依赖：P0-3、P0-5。

P1-2 指令对齐与评测门禁。现状证据：无 SFT 数据管线、无 DPO；QLoRA 12 条样本。差距：即使换上 7B 开源 instruct 模型，域内写作风格与拒答边界也未对齐。最小动作：先用 P0-1 的 300 条 SFT + 100 条偏好对对 3B–8B 做 LoRA-SFT → DPO，冻结 eval 做门禁，不达标不合并；RLHF/RLAIF 留到有在线流量后再说。验收判据：相对未微调基座，冻结 eval 胜率 ≥ 60%（人工盲评 n≥100），且通用指令集回退 ≤ 3pp。前置依赖：P0-1、P0-2、P0-4。

P1-3 记忆参与决策。现状证据：五层存储完备，`AICore` 只做 `memory.get` 精确匹配。差距：存了但没进 prompt。最小动作：在上下文构建阶段按「时近性+重要性+相关性」召回 Top-k，同时注入 1–2 条原始片段与 1 条提炼摘要（依 LongMemEval 结论[citation:17]），并记录 `memory_hits` 到 trace；加「记忆是否改变输出」的消融测试。验收判据：LongMemEval 风格自建 100 问，开启记忆较关闭准确率提升 ≥ 10pp；关闭记忆后同一问题答案不出现“幻觉式记得”。前置依赖：P0-3。

P1-4 长上下文与分层生成。现状证据：自研 LM ctx 512；`generate` 无大纲阶段。差距：写不了长篇，且长文一致性无保障。最小动作：写作路径改为「大纲（LLM）→ 分段生成（带 carry-over 摘要与人物/设定卡）→ 一致性校验（rerank + 规则）」，参考 AgentWrite 的分解思路[citation:18]；自研 LM 只做段内续写或候选打分。验收判据：5,000 字以上成品在 P0-1 金标维度（人设一致、前后矛盾、重复）人工扣分 ≤ 1/5；跨段实体矛盾自动检测召回 ≥ 0.9。前置依赖：P0-3、P0-4。

P1-5 生成域定位。现状证据：生成器「打工人/工位/需求变更群」vs 内容库仙侠/克苏鲁，三种接法均无效。差距：回流数据与目标域错配，飞轮空转。最小动作：二选一并写进契约——(a) 把生成域改为目标域（用目标域语料做 SFT + 领域 prompt），或 (b) 承认 peasy 是通用对话、ai-dacao 是写作专域，两者只在「判官与 eval」层耦合，不做生成物回流。推荐 (b)，成本最低且符合两仓 contract 分工。验收判据：回流样本目标域占比 ≥ 90%（a 方案）或回流管道显式关闭并原因入档（b 方案）；连续 3 轮回流后冻结 eval 不下降。前置依赖：P0-2、P0-4。

### P2：锦上添花与长期

P2-1 外部评测自证常态化：每月跑一次公开基准子集 + 人工盲评，结果与版本绑定存档；上线前必须过 guardrails 红队集。P2-2 运行时矩阵化：`openai_compat` 已统一 HTTP，补 vLLM 连续批处理压测（并发 1/16/64 的吞吐与 P95）与 Ollama CPU 降级路径的自动探测[citation:19]。P2-3 A2A 从「卡片」走到真实 task 生命周期（submitted/working/input-required/completed），与现有检查点打通。P2-4 自进化：按综述的四维度框架，先演化 prompt/记忆/工具描述（不改权重），再考虑在线 DPO；遵守「安全不降、性能不降」的自进化三定律[citation:4]。P2-5 多模态感知（图像/音频）与 GUI agent，当前全仓无相关实现，属口径 B 外围。

## 六、分阶段改造路线

路线的基本原则是**每阶段都能独立证伪、都能回滚、都不动上一阶段的契约**。两仓现有的 `contracts/validate.py`、`contract_smoke.py`、span 坐标断言、checkpoint/resume 是天然的回归网，每阶段必须复用而不是重写。

### 阶段 0：评测诚实化（零模型改动，1 周）

动作：冻结 `eval_frozen_v1`（从现有金标中剔除 3 条泄漏与 24.4% JSON 残渣，MinHash 去重）；启动 300 条人工标注 + 100 条偏好对；给 `judge.py` 加 `CalibratedJudge` 包装 `CallableJudge`，输出敏感性/特异性与 Rogan-Gladen 校正分；把 v3 的 0.9398 在文档里改标为「同源构造集准确率，不可外推」。复用工具：`eval`/`bench`/`audit` 子命令、`trace doctor`、`QualityService.manifest`。

验收命令（等价判据）：

```bash
python main.py eval --eval-set eval_frozen_v1 --judge calibrated --report ci
python main.py audit --check lineage,dedup,eval-overlap --fail-on violation
# 判据：train∩eval 精确重复=0；κ≥0.7；judge 敏感性/特异性≥0.85
```

不达标就停在阶段 0——这比带着假指标进阶段 1 便宜得多。

### 阶段 1：接线，让真 LLM 成为默认生成核心（1–2 周）

动作：新增 `LLMBackedResponder` 接入 `AICore.respond()` 前段；`openai_api.py` 透传完整 messages/tools；`ModelRouter` 配置 `quality_first` + `Budget` + `CircuitBreaker`；规则流水线保留为 `degraded` 回落；`hf_local` 固定承担 embed/rerank。复用工具：`ModelRouter` 全部策略与熔断、`openai_compat` 的 tool_calls/SSE 解析、`guardrails` 输入输出护栏、`telemetry` span。

验收命令：

```bash
peasy serve --provider openai_compat --model ${LLM_ENDPOINT_MODEL} --features.llm_primary=true
peasy eval --suite unseen_instructions_50 --compare rule_vs_llm --human-sample 50
curl -s localhost:8000/v1/chat/completions -d '{"messages":[{"role":"system","content":"你是写作助手"},{"role":"user","content":"..."}],"tools":[...]}' | jq '.choices[0].message.tool_calls'
python tools/contract_smoke.py   # 契约零回归
# 判据：LLM 合格率≥80% 且规则≤30%；多轮 system/history 不再被丢弃；降级路径 trace 标 degraded=true
```

阶段 1 结束即可对外宣称「口径 A 第 1–2 项已达成」，其余仍为未达，不得整体宣称「已是 AI」。

### 阶段 2：Agent 闭环（2–3 周）

动作：实现 `ModelPlanner`（复用 `orchestration/agents.py:250` 的 `build_graph()`，只替换 plan 节点）；observation 以 `role=tool` 回灌；接 `ReflectionStep`——失败时把 error observation + 规则校验结果送回模型自我修正（Reflexion 形态[citation:2]）；权限/审批令牌/沙箱全部沿用现有实现，不新写。复用工具：状态图、检查点、副作用台账、5 内置工具、审批令牌防重放、哈希链审计、`DenyTool` 默认拒绝策略。

验收判据（等价命令）：

```bash
peasy agent eval --suite react_tasks_20 --runs 3 --metric pass^k --max-turns 8
bfcl-style run --tools 50 --provider openai_compat
# 判据：pass^3≥80%；故意失败任务重试成功率≥90%；每步 tool_call 与权限决策可在 trace 复盘；越权调用 0 次
```

同时把 `SingleStepPlanner` 保留为 `offline` 降级，不删除——零依赖定位需要它。

### 阶段 3：数据飞轮闭环（3–6 周，与阶段 2 尾段并行）

动作：接通 `adopt → feedback → lineage → 冻结 eval 门禁 → SFT/DPO → 重新评测`；feedback 从「只收 p_good≥0.8 的 5 条好样本」改为「好样本 + 被 reject 的差样本」组成偏好对；判官仅做初筛，终判走阶段 0 的校准层；生成域按 P1-5 选 (b)，peasy 回流只回流**对话偏好**不回流**小说正文**。复用工具：`feedback`/`ledger`/`route` 子命令、`QualityService.train/select`、可复现 tokenizer 与续训三件套（optimizer/rng/step）。

验收判据：

```bash
python main.py pipeline --stages generate,review,select,adopt,feedback --round 3 --dump-lineage
python main.py bench --base eval_frozen_v1 --gate -- Promotion=auto
# 判据：连续 3 轮 lineage 完整率 100%；每轮冻结 eval 不下降（下降即自动回滚权重）；
# 偏好对≥100/轮；合成占比与 real 比例写入 manifest；DPO 后人工盲评胜率≥60%
```

若三轮后冻结 eval 不升反降（仓内 E1 已有此先验[citation:14] 底稿 E1），正确动作是停训、改判据，不是加数据。

### 阶段 4：自研模型与长期（季度级，不与前四阶段抢资源）

动作：自研 LM 定位改为「域内续写/候选生成/蒸馏目标」，ctx 从 512 扩到 4K–8K 并上 KV cache（当前 47 token/s 无 KV cache）；词表从 3,305 回到多语种 ≥ 32K 以止损通用性；语料按 Chinchilla 20:1 规划（12M 档需约 2.4 亿 token，估算），达不到就明确只做 smoke；用大模型蒸馏 + 非同源判官筛选替代「自己训自己」；口径 B 相关（自主目标、世界模型、持续学习）单独立项研究，不纳入本路线验收。

验收判据：val loss 相对同参数基线下降 ≥ 5%；在冻结 eval 的域内续写任务上不低于阶段 1 外部模型的 70%；任何 `production_ready=true` 必须同时有非同源金标报告，否则 `model_cli` 继续强制 `status=smoke`（保持 `HANDOFF.md:143` 的纪律）。

### 路线依赖图（文字版）

阶段 0（金标/冻结 eval）→ 阶段 1（ModelRouter 进主链路）→ 阶段 2（ModelPlanner + tool_call 回灌）；阶段 3 依赖 0 与 2 的 trace 数据，可与 2 尾段并行；阶段 4 依赖 3 产出的数据与判官，且不得阻塞 1–3 上线。任一阶段失败回滚到上一阶段的 `degraded` 路径，系统仍可用（这是 Null 默认设计的真正价值）。

## 七、量化差距表

所有数字分三类标注：「仓内实测」为 2026-12 时点快照，不可跨机复用；「联网来源」标年份；「估算」为本报告按公开规模定律推算，非测量值。

表3：能力分级 L0–L7 与两仓当前位置

| 级别 | 定义 | 两仓位置 |
|---|---|---|
| L0 | 规则程序/关键词匹配 | 已达成且覆盖完整 |
| L1 | 统计生成（Markov/n-gram） | 已达成，默认兜底 |
| L2 | 判别式小模型（TextCNN/质量分类器） | 已达成，作打分器 |
| L3 | 预训练小 LM（12M/ctx512） | 已达成，smoke 级 |
| L4 | 指令微调 LLM 接入主链路 | 通道有，未接线 |
| L5 | Agent 闭环（规划-行动-观察-反思） | 未达，脚本替代 |
| L6 | 数据飞轮自改进（非同源评测+回流） | 框架有，闭环断 5 处 |
| L7 | 自主目标/持续学习/世界模型 | 无实现 |

读法：主口径 A 的终点是 L6，当前稳定在 L3 顶部、L4 门口，**需跨 L4、L5、L6 共 3 个层级**；其中 L4 是 1 处接线、L5 是 1 个 planner + 回灌、L6 是 5 处断点。若只要求「能稳定完成开放域任务」（口径 A 前六条），跨 L4→L5 两个层级即可，阶段 0–2 完成即达成。口径 B 对应 L7，与 L6 之间不是量变。

表4：数量级对照（估算/口径已标）

| 维度 | 仓内（2026-12 实测） | 对照 | 差距 |
|---|---|---|---|
| 参数 | 12.04M（最优档） | 3B–8B 本地指令模型 | 约 250–670 倍 |
| 参数 | 12.04M | Chinchilla 70B（2022） | 约 5,800 倍 |
| 训练 token | 2.70M | 12M 档×20（Chinchilla） | 约 89 倍 |
| 训练 token | 306M 档需 6.1B | 底稿口径 | 约 2,470 倍 |
| 上下文 | 512 token（≈380 汉字） | 32K 长文生成（LongWriter 2024） | 约 64 倍 |
| 词表 | 3,305 | Qwen2 原 151,643 | 缩至 2.2% |
| 金标 | 40 条无 label | 建议 300 条 + κ≥0.7 | 从 0 起 |
| Agent 可靠性 | 未测（脚本无 pass^k 意义） | pass^3≥80% 目标 | 无基线 |

规模定律口径说明：Chinchilla 的「20 token/参数」是等算力下的经验最优比，Kaplan 口径偏重参数（N_opt∝C^0.73），2025 年研究显示该比值随任务变化、推理任务更吃数据[citation:14][citation:15]；因此表中的「89 倍 / 2,470 倍」是量级感，不是达标线。真正该记住的是：**自研 LM 与「可用指令模型」之间隔的是 2–3 个数量级的参数与 2–3 个数量级的数据，且数据质量（金标、lineage、去重）的缺口比数量更致命**——仓内 E1「数据越多金标越差」已经实证了这一点。

若硬按口径 B：自主设定目标需要「模型能提出并评估自己的子目标」，当前 `ScriptedPlanner` 的目标来自 YAML；持续学习需要在线权重更新且不灾难性遗忘，当前只有离线续训与 prompt/记忆级适配；世界模型与因果推理需要结构化环境模型与干预数据，全仓无相关实现。这三项的差距不是「多少倍算力」能回答的——它要求新的训练范式（在线 RL/环境交互）、持续学习机制与可干预的世界表征，属于研究议题。诚实的表述是：**口径 B 的距离无法用本路线图量化，也无法通过改造补齐**。

## 八、风险与不成立条件

第一，全部代码结论依赖本机 2026-12 时点快照。两仓是压缩包解压态，未跑全量测试与真实 GPU 推理；`hf_local` 的 chat/embed/rerank「实测 GPU 通过」来自仓内文档声明（`MODEL-USAGE-GUIDE.md`），本报告未复现。换机器、换 transformers/vLLM 版本后 `capabilities()` 上报与 tool_call 解析行为可能变化，验收命令必须在目标机重跑。

第二，仓内所有性能数字（47 token/s、val loss 3.876、0.9398、×0.93–×1.08、UNK 40.2%）都是**仓内实测/文档声明**，不可与本报告引用的联网数字（GAIA 80+、τ-bench pass^k、mem0 LoCoMo 66.88%、Chinchilla MMLU 67.5%）放在同一张排行榜里比较，它们测的不是东西。

第三，改造会冲击两仓的自我约束。`peasy-ai` 的零三方依赖定位：`ModelRouter` 走标准库 urllib 没问题，但 `hf_local` 已依赖 torch/transformers，若把 LLM 设为默认，离线无模型环境必须保留 `NullProvider` + 规则回落，否则违背「默认行为与 1.x 一致」的兼容承诺（`runtime.py:19`）。`ai-dacao` 的 `agent.contract.yml` 禁止它做会话总控，因此阶段 1–2 的主战场必须在 peasy-ai，ai-dacao 只提供判官、金标与训练数据；把 agent loop 塞进 ai-dacao 会破坏 contract 与 span 坐标契约。`openai_api.py` 从「只做形状翻译」改为透传 tools 后，需重跑 `contract_smoke.py` 与两种 transport（进程内/stdio JSON-RPC）逐字段一致性断言。

第四，判官换成外部 LLM 会引入新的偏差与成本。`openai_compat` 的 `Budget` 与 `UsageMeter` 必须给 judge 单独设额度；裁判与生成器必须不同厂商（同源自偏好偏差可达 ±90%[citation:7]）；裁判不可用（Spearman<0.7）时应退回「只 escalate 不自动 reject」，不要硬自动决策。

第五，许可约束需逐 provider 核对，仓内已做过功课（`CONSTRUCTION-LOG.md:603-703`）：HanLP 2.x 代码 Apache-2.0 但**中文模型仅供研究与教学使用**，多语种模型 CC BY-NC-SA 4.0，商业落地不可直接打包；LTP 许可更严，仓内结论是「不该装」，不能列为推荐依赖；Stanza 代码与 zh-hans 模型均为 Apache-2.0、可商用，是已找到的真替代（`StanzaProvider` + `UPOS_POS` 映射已写入，模型 720MB→880MB）。两仓自身 LICENSE 存在（均见仓库根），混用前需确认派生分发条款。外部 LLM API 的数据出境与内容合规另行评估，本报告不涉及。

第六，基准本身会骗人。τ-bench 无操作 agent 可通过 38% 任务、WebArena 评判造成 1.6–5.2pp 误判、OSWorld 因过期选择器低估 28%[citation:10]，所以验收一律用自建金标 + pass^k + 人工抽检，公开榜单只作外部锚点。另，RocketEval / Select-then-Route / DetectRL-ZH 无法确认出处，仓内若引用过其结论应在文档中标注「待核」；MIRAGE 属实但评的是检测而非写作质量[citation:20]，不能拿来论证写作判官的上限。

第七，阶段 3 存在「飞轮反转」风险。仓内 E1 已显示加数据可能让金标变差，若连续两轮冻结 eval 下降，正确动作是停训、改判据、缩小数据，而不是加大训练量；这条应写进 `pipeline` 的自动门禁而非靠人记得。

## 九、参考来源

### 联网来源

[1] https://new.qq.com/rain/a/20260907A0BJC900
> Agent 真正的分水岭不是"会思考",而是建立了 模型 ￫ 动作 ￫ 环境 ￫ 观察 ￫ 模型 的闭环。

[2] https://news.qq.com/rain/a/20260511A06Y6R00
> OpenAI的SDK支持agent作为工具(专家处理有界子任务)和移交(专家接管完整控制权)。LangGraph将子agent实现为嵌套状态图。

[3] https://news.qq.com/rain/a/20260709A03G5E00
> 让文档触手可及:Claude 会沿用你代码库里已有的模式与约定。给你一种自检的方式

[4] https://new.qq.com/rain/a/20250821A04QJZ00
> 这些系统通过与环境的持续交互并获得反馈,自主优化内部组件,目标是适应变化的任务、上下文和资源

[5] https://news.qq.com/rain/a/20240819A03YN400
> 只有在人为设置的环境中,丢弃原始数据、只留下生成的新数据时,才会发生模型崩溃。

[6] https://news.qq.com/rain/a/20260109A07A3F00
> 如果没有标签来直接测准确率就必须有标签来校准评判者。真实值绕不开,只是换了个使用方式。

[7] https://finance.sina.com.cn/tech/roll/2025-11-28/doc-infyxfiq7597600.shtml
> 在 ArenaHard 数据集上,自我偏好偏差幅度从 - 38% 到 + 90% 不等。

[8] https://view.inews.qq.com/k/20260909A0CIAT00
> pass^k:衡量智能体在k次独立重复执行同一任务时,是否每次都能成功的指标。

[9] https://baike.baidu.com/item/Berkeley Function-Calling Leaderboard/67458760
> 2025年11月3日,BFCL V4发布,引入整体性代理评估(Holistic Agentic Evaluation)

[10] https://news.qq.com/rain/a/LNK2025071505497200
> τ-bench 则通过子字符串匹配与数据库状态匹配来评估智能体的表现,这使得一个｢无操作｣智能体竟然能通过 38% 的任务｡

[11] https://m.thepaper.cn/rss_newsDetail_23343195
> DPO 使用变量的变化来直接定义偏好损失作为策略的一个函数,无需显式的奖励模型或强化学习。

[12] https://www.ai.pku.edu.cn/info/1086/3670.htm
> 前者以题解正确性、约束满足等二元信号替代奖励模型(如 RLVR、GRPO/DeepSeek-R1)

[13] https://www.zhonghongwang.com/show-140-481423-1.html
> 后训练的核心目标,不是产出一批格式合规的样本集合,而是构建定向训练信号

[14] https://m.thepaper.cn/newsDetail_forward_33459095
> Kaplan在统计参数量时把embedding排除在外,Chinchilla则把它算进去了。

[15] https://news.qq.com/rain/a/20260822A03J9J00
> 最优配比应接近每参数20个Token,参数和数据应当近似同步增长。

[16] https://baike.baidu.com/item/%E8%87%AA%E6%88%91%E8%BF%9B%E5%8C%96%E6%99%BA%E8%83%BD%E4%BD%93/68126417
> 将自我进化智能体这一复杂领域比作一座正在建造的大厦,并提出从四个基本维度来理解其发展

[17] https://news.qq.com/rain/a/20261116A07UTP00
> 仅使用提炼记忆,六类任务平均准确率为71.2%;同时检索原始片段与提炼事实,达到86.1%。

[18] https://baike.baidu.com/item/LongWriter/67293824
> 将超长文本生成任务分解为可管理的子任务,使现有LLMs能生成超过20,000字的连贯输出。

[19] https://www.163.com/dy/article/K7TFC7JR0519EA27.html
> llama.cpp 并不支持、也大概率永远不会支持张量并行

[20] https://paper.sciencenet.cn/htmlnews/2025/8/549711.shtm
> MIRAGE是17个能力强大的大模型联合命题……现有检测器的准确率从在简单数据集上的90%骤降至约60%

[21] https://new.qq.com/rain/a/20260522A04EVA00?refer=cp_1009
> MCP主打工具接入,A2A专注于智能体之间的通信与协作,函数调用搞定结构化输入

### 仓内关键文档与代码（2026-12 时点快照）

- ai-dacao：`docs/AI-DACAO-NORTH-STAR.md`（N1–N5、实测审计）、`docs/ABILITY-TRACK.md`（E1 负结果、词表收缩）、`docs/STATUS-2026-12-05.md`（LM 各档实测）、`docs/QUALITY-MODEL-STATUS.md`（同源泛化未知）、`docs/PIPELINE-GAPS.md`（生成域不连续、signal=weak）、`docs/INTERFACES-2026-12-06.md`（route 四 action）、`docs/ENHANCEMENT-PLAN-2026-12-06.md`（C1/C2/A3/B2）、`docs/FRAMEWORK-V3.md`（POS UNK 40.2%、假断言教训）、`docs/CONSTRUCTION-LOG.md`（HanLP/LTP/Stanza 许可核实）、`HANDOFF.md`（smoke 强制标记）、`app/wiring.py`、`adapters/quality_inproc.py`、`main.py`。
- peasy-ai：`docs/ARCHITECTURE.md`（P0 未接线、Null 默认、目标请求链）、`docs/E2E_NEURAL.md`（Neural 0.10–0.16 vs Markov 0.75）、`docs/MODEL-USAGE-GUIDE.md`（hf_local 能力边界）、`src/easy_ai/ai/core.py`、`src/easy_ai/ai/pipeline.py`、`src/easy_ai/reasoning/__init__.py`、`src/easy_ai/nlu/__init__.py`、`src/easy_ai/orchestration/agents.py`、`src/easy_ai/kernel/runtime.py`、`src/easy_ai/models/router.py`、`src/easy_ai/models/providers/{openai_compat,hf_local,local_tiny}.py`、`src/easy_ai/interfaces/openai_api.py`、`src/easy_ai/evaluation/judge.py`、`tools/contract_smoke.py`。
