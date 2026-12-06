# ModelScope 开源候选名单（增强 peasy-ai / ai-dacao，2026-12-06）

> 口径承接 `HANDOFF.md` 第二节：`hf_local` 直接支持 ModelScope 快照目录；来源标注「HF / ModelScope」二选一；
> **国内下载优先 ModelScope**。本名单只收 ModelScope 在架资源，全部 Apache-2.0 或同等宽松许可（铁律 0 兼容）。
> 时点快照（2026-12-06），体量与版本会漂，动手前现场核对模型页。

## 一、需求缺口矩阵（先对缺口，再挑项目）

| 缺口 | 归属 | 现状 | 来源 |
|---|---|---|---|
| **embed（嵌入）** | peasy-ai | 文档 §2.4 如实声明「不提供 embed」——当前只能走 ollama/openai_compat | MODEL-USAGE-GUIDE |
| **rerank（重排）** | peasy-ai | 同上，无本地 rerank | 同上 |
| 长文写作 LLM | ai-dacao `write` | 无本地写作模型；hf_local 已通 Qwen2.5-0.5B（GPU 实测） | HANDOFF §2.3 |
| 审校（错别字纠错） | ai-dacao `write`/审校 | 无纠错模型 | README |
| 实体抽取（人物/地点/组织） | ai-dacao 设定管理 | 无 NER | README |
| 微调训练管线 | ai-dacao 训练 | gguf/textgen/ml extras 已备，无微调框架 | pyproject |
| 评测框架 | 两项目 | peasy-ai eval 自研（run/compare/report）；无 CMTEB 对口 | main.py |
| 国内下载管道 | 共用 | 无 modelscope SDK | HANDOFF |

## 二、候选总表（按优先级梯度）

| 优先级 | 候选 | ModelScope ID | 体量 | 许可 | 补哪个缺口 | 接入工作量 |
|---|---|---|---|---|---|---|
| **P0** | Qwen3-Embedding-0.6B | `Qwen/Qwen3-Embedding-0.6B` | 1.21GB | Apache-2.0 | embed | 中（hf_local 需新增 embed 能力） |
| **P0** | Qwen3-Reranker-0.6B | `Qwen/Qwen3-Reranker-0.6B` | ~1.2GB | Apache-2.0 | rerank | 中（同上，单塔打分） |
| **P0** | modelscope SDK | `pip install modelscope` | — | Apache-2.0 | 国内下载管道 | 小（snapshot_download 一行） |
| **P1** | Qwen3-4B-Instruct-2507 | `Qwen/Qwen3-4B-Instruct-2507` | safetensors 8GB / GGUF Q4 4.1GB | Apache-2.0 | 长文写作（256K 上下文，50 万字小说社区实测） | 小（hf_local 即用，需宿主 GPU） |
| **P1** | LongWriter-6k-filtered | ModelScope 数据集 | 666 条 | 开源 | 写作长文训练 | 中（ms-swift 退火配方已验证） |
| **P1** | ms-swift | `pip install ms-swift` | — | Apache-2.0 | 微调管线（LoRA/QLoRA/GRPO，默认走 ModelScope 下载） | 中（torch/transformers 版本对齐） |
| **P2** | macbert4mdcspell_v2 | `Macadam/macbert4mdcspell_v2` | ~400MB | Apache-2.0 | 审校纠错（CSC） | 中（BERT 类 pipeline，非 generate 面） |
| **P2** | RaNER 中文 NER | `iic/nlp_raner_named-entity-recognition_chinese-base-finance` 等 | ~410MB | Apache-2.0 | 设定实体抽取 | 中（StructBERT-CRF，pipeline） |
| **P2** | evalscope | `pip install evalscope` | — | Apache-2.0 | CMTEB/MTEB 评测后端 | 小-中（与 peasy-ai eval 对接） |
| **P3** | Qwen3-8B | `Qwen/Qwen3-8B` | 16GB+ | Apache-2.0 | 写作/角色扮演高配 | 小（hf_local） |
| **P3** | Qwen3-0.6B / 1.7B | `Qwen/Qwen3-0.6B` 等 | 1.4-3.4GB | Apache-2.0 | VM 内小杯对话（4GB 内存可跑 0.6B） | 小 |
| **P3** | GGUF 全家桶 | `Qwen/Qwen3-Embedding-0.6B-GGUF` 等 | 量化 | Apache-2.0 | ai-dacao `gguf` extra 对口 | 小（ollama 直拉） |
| **P3** | C-MTEB 数据集族 | `C-MTEB/T2Retrieval` 等 35 个 | 按需 | 开源 | embed 评测基准 | 中 |

## 三、分优先级说明

### P0 —— 直接补文档声明的缺口，hf_local 同族架构，最小验证成本

- **Qwen3-Embedding-0.6B / Qwen3-Reranker-0.6B**：通义实验室 Qwen3 系列，MTEB/CMTEB 榜表现强；与已实测的 Qwen2.5-0.5B-Instruct 同族（tokenizer 已验证零改动兼容）。**工作量核心在 peasy-ai 侧**：hf_local 目前只有 `chat`（generate 面），embed 取 last-token 池化、rerank 单塔打分都是新方法——但这是把「边界如实声明」翻页成「能力上线」的正路。
- **modelscope SDK**：`snapshot_download('Qwen/Qwen3-Embedding-0.6B', cache_dir=...)` 落地即是「国内下载优先 ModelScope」口径的工程化；CLI `modelscope download` 支持断点续传。

### P1 —— 写作能力跃迁（ai-dacao 主线）

- **Qwen3-4B-Instruct-2507**：4B 级唯一原生 256K 上下文；社区 50 万字小说生成实测口碑好；官方 GGUF Q4_K_M 4.1GB 可量化部署。VM 4GB 内存跑不动（宿主 GPU 或 16GB+ 内存机 + 量化）。
- **LongWriter-6k-filtered**：清华系长文写作数据精选（6000→666 条双过滤），配 ms-swift 退火训练配方已开源验证（Qwen2/GLM4 双基座）。ai-dacao `write` 训练的对口语料。
- **ms-swift**：ModelScope 官方微调框架，`swift sft` 一条命令 LoRA（3090 单卡 13GB 跑 Qwen3-4B 自认知微调的官方样例）；内置 evalscope 评测后端；默认从 ModelScope 拉模型（与 HANDOFF 口径天然一致）。**风险项**：transformers 版本窗口（>=4.33，推荐 4.57/5.12）需与宿主已实测的 5.15.1 对齐验证。

### P2 —— 场景增强（审校/实体/评测，需要新接入面）

- **macbert4mdcspell_v2**：macro-correct 项目的 CSC 纠错权重（MacBERT 底座，MDCSpell 架构），ai-dacao 审校场景直接对口；注意其 README 修复过纠问题的 mask 策略说明。
- **RaNER**：通义 StructBERT-CRF，金融/银行等垂类 NER（人名/组织/地点/职称）。ai-dacao 小说设定管理（人物-地点-组织抽取）对口；垂类域外效果需自测（模型页已如实声明）。
- **evalscope**：ModelScope 官方评测框架，C-MTEB 35 数据集开箱；peasy-ai eval（自研 run/compare/report）可把它当 embed 指标的外部裁判，避免自证。

### P3 —— 储备

- Qwen3-8B（16GB 权重）：宿主高配档写作/角色扮演，等 P1 落地后再议。
- Qwen3-0.6B/1.7B 文本模型：VM 4GB 内存内唯一可跑的对话档（0.6B），做 VM 内端到端冒烟用。
- GGUF 全家桶：ai-dacao `gguf` extra 已备 `gguf>=0.10`，GGUF 版 embedding 可走 ollama 直拉（`ollama pull modelscope.cn/Qwen/Qwen3-Embedding-0.6B-GGUF`）。
- C-MTEB 数据集族：embed 上线后的评测基准，先 P0 后 P3。

## 四、对齐与风险

1. **许可**：全部 Apache-2.0（Qwen 系/macro-correct/RaNER/ms-swift/evalscope）——铁律 0 兼容，商用无碍。唯一注意 PatronusAI 等第三方 Qwen3 微调混入搜索结果（协议标 other），**不收**。
2. **版本对齐**：宿主实测 transformers 5.15.1 + torch 2.13.0+cu126 可用（HANDOFF §2.3）；ms-swift 推荐 4.57/5.12——引入 ms-swift 时先在宿主 venv 做版本共存验证，别直接动现役环境。
3. **硬件分档**（2026-12-06 时点）：VM four-repo-dev 4GB 内存 → 只跑 0.5B/0.6B 级；本机 16GB → 量化 4B；GPU 宿主（cu126 实测机）→ 8B。名单体量数字会漂，下载前核对模型页。
4. **来源标注纪律**：接入后每个模型在 config 的 `models.providers` 里记 `model_dir` + 来源（HF/ModelScope 二选一），不混写。

## 五、建议落地顺序

```
P0 modelscope SDK（一行，先通下载管道）
 → P0 Qwen3-Embedding-0.6B（hf_local 加 embed 方法 + peasy-ai index/knowledge 对接）
 → P0 Qwen3-Reranker-0.6B（同架构复用）
 → P1 Qwen3-4B-Instruct-2507（宿主 GPU hf_local 即用）
 → P1 ms-swift + LongWriter-6k-filtered（ai-dacao 写作微调管线）
 → P2 审校/NER/evalscope（按 ai-dacao 审校需求节奏）
```

---
*调研：WorkBuddy 会话 2026-12-06-10-17-28；口径承接 peasy-ai HANDOFF.md 第二节；名单为时点快照，动手前现场核对。*
