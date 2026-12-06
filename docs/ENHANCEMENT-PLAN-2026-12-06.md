# AI 增强方案（peasy-ai / ai-dacao × ModelScope，2026-12-06）

> 承接 `MODELSCOPE-CANDIDATES-2026-12-06.md`（候选名单）与 `HANDOFF.md` 第二节（ModelScope 纳入口径）。
> **拓扑口径**：体系已是**七仓协同开发**——govrule / agent / allin / allin-governance /
> allin-PKM + **peasy-ai / ai-dacao**（本方案增强的两仓）。VM 名 `four-repo-dev` 是历史命名，
> 不代表仓数；VM 内工作根 `C:\Users\dev\src\four-repo` 已纳入 7 仓。
> 本方案把候选变成**分阶段落地路径**：每阶段 = 动作 + 改动文件 + 验收命令 + 风险。
> 时点快照，动手前现场核对（模型页/版本号会漂）。

## 零、现状盘点（写方案前实测）

- `hf_local` provider：280 行，仅实现 `chat`/`stream`（generate 面）；Qwen2.5-0.5B-Instruct GPU 生成已实测通（HANDOFF §2.3）。
- **契约已备，改造点收敛**：`ModelCaps.embeddings/rerank` 字段已存在（models/base.py）；`NullProvider.embed/rerank` 方法签名已定义；knowledge 侧 `ProviderReranker` 已会调 `provider.rerank(query, texts)`（knowledge/rerank.py）；向量索引现用 `HashingEmbedder`（256 维哈希占位，vector.py）。
- ai-dacao：`gguf/textgen/ml/cst/peasy` extras 齐；`eval`（gold 判据分级）已跑通；正文 141MB 已拆独立仓（REPO-SPLIT）。
- 硬件分档：VM four-repo-dev 4GB（0.5B/0.6B 级）；本机 16GB（量化 4B）；GPU 宿主（cu126 实测机，8B 级）。

## 阶段 A（P0）：下载管道 + embed/rerank 能力上线

### A1. modelscope SDK（半小时）

- 动作：`pip install modelscope`；写 `tools/fetch_model.py` 薄壳封装 `snapshot_download`（`cache_dir` 落 `D:\models\modelscope`，避免 C 盘）。
- 验收：`python tools/fetch_model.py Qwen/Qwen3-Embedding-0.6B` → 快照目录含 `config.json + *.safetensors + tokenizer`。
- 改动文件：peasy-ai `tools/fetch_model.py`（新）、`pyproject.toml`（`[download]` extra：`modelscope>=1.23`）。

### A2. hf_local 加 embed/rerank（核心改造，1-2 天）

- **改动点：`models/providers/hf_local.py` 单文件**（契约不动）：
  - `embed(texts)`：Qwen3-Embedding 官方推理式——query 加 `Instruct: {task}\nQuery:{q}` 前缀，doc 不加；last-token 池化（left-padding 时取末位）+ L2 归一化；`max_length 8192`。
  - `rerank(query, docs)`：Qwen3-Reranker 单塔打分——`<|im_start|>system\nJudge whether the Document meets...` 模板 + yes/no token 概率差。
  - `capabilities()` 上报 `ModelCaps(embeddings=True, rerank=True)`（按 provider 配置分开关：`enable_embed` / `enable_rerank`，避免 0.5B 对话模型虚报）。
- **配置面**：`models.providers.hf_embed` / `hf_rerank` 两个新 provider 节点（type=hf_local，`model_dir` 指各自快照）；与 `hf_chat`（现有）并存，路由按任务选。
- **knowledge 对接**：`MemoryVectorIndex` 的 `embedder` 参数化——`manifest.embedding` 从 `"hashing"` 扩到 `"provider"`（走 provider.embed），索引升级；旧哈希索引保留为离线兜底（`local_tiny` 路由不变）。
- 验收：
  ```
  peasy-ai model probe hf_embed          # caps.embeddings=True
  peasy-ai index build --embed provider  # 向量维度 1024（Qwen3-0.6B）
  peasy-ai index query "..." --rerank provider
  pytest tests/test_hf_local.py -q       # 原有契约不回归
  ```
- 风险：transformers 5.x 的 `AutoModel` 对 Qwen3-Embedding 架构（Qwen3Model + 自定义池化）零改动支持已由官方 README 确认；OOM 兜底 `dtype=float16` + `max_length 4096` 降档。

### A3. CMTEB 小样自证（防自嗨）

- 动作：`pip install evalscope`，跑 `evalscope mteb --model Qwen3-Embedding-0.6B --tasks T2Retrieval,T2Reranking`（C-MTEB 子集 2 任务）。
- 验收：与魔搭官方 MTEB-R/CMTEB-R 数字同量级（±2%）→ embed 实现正确。
- 说明：evalscope 在此只当外部裁判，不并入 peasy-ai 运行时依赖。

## 阶段 B（P1）：写作能力跃迁（ai-dacao 主线）

### B1. Qwen3-4B-Instruct-2507 宿主部署（半天）

- 动作：GPU 宿主 `snapshot_download`（safetensors 8GB）→ `PEASY_HF_MODEL_DIR` 指向 → `peasy-ai model chat --provider hf_local`。
- 验收：256K 长文续写冒烟（喂 3 万字前文 + 续写 500 字，检查设定一致性）；`ai-dacao` 侧经 `peasy` extra（easy_ai.quality）间接消费，无需改 ai-dacao 代码。
- 本机 16GB 无 GPU 档：GGUF Q4_K_M 4.1GB 走 ollama（`openai_compat` provider 指 ollama 端点），hf_local 不强求。

### B2. ms-swift 微调管线（2-3 天，独立 venv！）

- **版本纪律**：新建独立 venv `d:\venvs\swift`——`pip install "ms-swift>=4.5.3" "transformers>=5.6,<5.17"`（社区实测组合）；**不得动宿主现役 peasy-ai venv**（其 transformers 5.15.1 是 hf_local 实测基线，两环境隔离，PYTHONNOUSERSITE=1）。
- 训练数据：ai-dacao `write` 正文切章 → messages JSONL（`{"messages":[{system},{user 前 3 章摘要+指令},{assistant 本章}]}`，`split -l 5000` 分片 + shuffle）。
- 训练配方（GPU 宿主 QLoRA 档）：
  ```
  swift sft --model Qwen/Qwen3-4B-Instruct-2507 --tuner_type lora
    --dataset write_sft.jsonl --lora_rank 16 --lora_alpha 32
    --max_length 8192 --torch_dtype bfloat16 ...（社区 QLoRA 实测：7B 4bit 峰值 8.7GB）
  ```
  长文长度遵循增强：官方退火配方 `--dataset longwriter-6k-filtered#666 --loss_name long-ce`（13.6K 混合数据 2 epoch 达最佳，社区验证）。
- 产物：`swift export --merge_lora true` → 合并模型 → `PEASY_HF_MODEL_DIR` 指向 → 回归 A2 验收链。
- 验收：ai-dacao `eval` 跑 gold 判据分级，对比基座/微调版（SL 长度遵循 + SQ 质量双指标，对齐 LongWriter 论文口径）。
- 风险：QLoRA batch_size>1 易 OOM（社区实测，保持 1 + grad_accum 16）；bfloat16 比 float16 稳（NaN 教训）；`--use_flash_attn true` 长文本必开。

## 阶段 C（P2）：审校 / 实体 / 评测（按 ai-dacao 审校节奏）

### C1. macbert4mdcspell_v2 审校（1 天）

- 调用：transformers pipeline（MacBERT4CSC 检测+纠正双头），或 macro-correct 库封装。
- 接入面：ai-dacao `write` 审校链新增 `corrector` 步骤（输入正文段 → 输出纠错 diff + 置信度）——**新适配层**（BERT 类非 generate，不走 hf_local），放 `adapters/`。
- 验收：SIGHAN-2015 风格自造错字集（50 条）F1 ≥ 0.75（社区 SIGHAN 基准 0.83）。

### C2. RaNER 设定实体抽取（1 天）

- 调用：`modelscope pipeline(Tasks.named_entity_recognition, 'iic/nlp_raner_...')`。
- 用途：小说设定管理（人物/地点/组织从正文抽取进 registry）；金融/银行垂类模型对小说域外效果**需先自测 20 条**再决定是否入库管线（模型页已声明域外衰减）。
- 备选：垂类不合则换 `iic/nlp_structbert_...` 通用 NER 或少量标注微调（ms-swift NER 样例现成）。

### C3. evalscope 常驻评测（半天）

- 动作：C-MTEB 全 35 任务 → peasy-ai embed 指标季度基线；`evalscope` 的 LLM 评测后端给 ai-dacao eval 当第二裁判（与自研 gold 分级互证）。
- 验收：评测报告 JSON 入 `artifacts/`（gitignore），INDEX 登记。

## 验收矩阵汇总

| 阶段 | 验收命令 | 通过判据 |
|---|---|---|
| A1 | `fetch_model.py Qwen/Qwen3-Embedding-0.6B` | 快照目录三件套齐 |
| A2 | `model probe hf_embed` + `index build --embed provider` | caps=True；1024 维向量落盘 |
| A3 | `evalscope mteb --tasks T2Retrieval,T2Reranking` | 与官方 CMTEB 数字 ±2% |
| B1 | 长文续写冒烟 | 设定一致性人工判 |
| B2 | ai-dacao `eval` gold 分级 | SL/S-avg 超 Qwen3-4B 基座 |
| C1 | 自造错字集 50 条 | F1 ≥ 0.75 |
| C2 | 小说域外 NER 自测 20 条 | 定性 → 决定入库 |
| C3 | CMTEB 全量季度跑 | 基线 JSON 归档 |

## 风险登记

1. **环境隔离**：ms-swift 独立 venv，不碰宿主 hf_local 实测基线（transformers 5.15.1）；LLaMA-Factory 类框架同装时 PYTHONNOUSERSITE=1（社区冲突先例）。
2. **版本窗口**：ms-swift>=4.5.3 配 transformers>=5.6（社区实测）；5.2.0 曾有锁版建议（5.3.0 兼容问题）——装前查 ms-swift release notes 当日口径。
3. **显存**：QLoRA batch=1 + grad_accum=16；7B 4bit 实测峰值 8.7GB（A10）；4B 更宽裕；flash-attn 长文本必开。
4. **模型页时效**：本方案体量/版本数字全部来自 2026-12-06 调研快照，动手前 `modelscope download` 现场核对。
5. **不碰的红线**：VM 4GB 内存不跑 4B+；core 零依赖不破（embed/rerank 全部挂 `[hf]` extra，缺依赖降级报 ProviderError——沿用 HANDOFF §2.3 既有降级语义）。

## 落地顺序（依赖图）

```
A1 SDK ──→ A2 embed/rerank ──→ A3 CMTEB 自证 ─┐
                                              ├→ B1 4B 部署 ──→ B2 swift 微调 ──→ C3 常驻评测
C1 审校（独立） ──→ C2 NER（依赖 C2 自测）────┘
```

## 落地状态（2026-12-06 18:27 复核，@DESKTOP-8RSV60V）

| 阶段 | 状态 | 证据 |
|---|---|---|
| A1 SDK | ✅ 完成 | `tools/fetch_model.py`（.bin/.safetensors 完整性判据）；5 个模型均经它下载 |
| A2 hf_local embed/rerank | ✅ 完成 | commit `b0dfc21`；GPU 实测 embed 1024 维语义排序 / rerank P(yes) 排序正确；peasy-ai 全量 527 passed |
| B1 4B 本地部署 | ✅ 完成 | RTX 3060 / G:\Python314；本地生成正确（383s 含加载）；见 ai-dacao 验收文档 |
| B2 QLoRA 微调 | ⚠️ 管线完成、效果未验 | commit `6d51e09`；exit=0，loss 2.212→2.084，但 `max_length 2048` 滤后仅 12 条有效样本——**非效果结论** |
| C1 审校 adapter | ✅ 完成 | commit `bac96fd`；50 例错字集 F1 0.833 / FP=0 |
| C2 NER adapter | ⚠️ adapter 可用、域外失效 | 20 条小说域外 0/20 抽出——按判据**不入库管线** |
| **A3 CMTEB 自证** | ❌ **未完成** | evalscope 未安装、C-MTEB 基准未跑；embed 正确性目前只有自造语义排序佐证，缺外部裁判 |
| **C3 常驻评测** | ❌ **未完成** | 季度基线未建立；peasy-ai eval 与 evalscope 未对接 |

### 未完成项与后续步骤（随方案一并记账）

1. **A3 evalscope CMTEB 自证**：`pip install evalscope` → `evalscope mteb --model <Qwen3-Embedding-0.6B 本地目录> --tasks T2Retrieval,T2Reranking` → 与官方 CMTEB-R 数字 ±2% 对齐。用途：验证 A2 的 last-token 池化实现不是「自证式正确」。
2. **C3 常驻评测基线**：CMTEB 全 35 任务季度跑；evalscope LLM 评测后端给 ai-dacao `eval` 当第二裁判（与自研 gold 分级互证）；结果 JSON 入 gitignored `artifacts/`，INDEX 登记计数。
3. **B2 效果复验**（条件项）：`max_length 28672` + `loss_name long-ce` + 666 条全量配方需更大显存/量化策略；当前 12 条小样只证明管线可跑。
4. **C2 NER 替换**（条件项）：换通用域 NER 或少量标注微调（ms-swift NER 样例现成）后重跑 20 条域外自测，再决定是否入库管线。

---

*方案：WorkBuddy 会话 2026-12-06-10-17-28；判据与版本以本文件为准，快照条款见各节。落地证据见 `ai-dacao/docs/ADAPTER-ACCEPTANCE-2026-12-06.md`。*
