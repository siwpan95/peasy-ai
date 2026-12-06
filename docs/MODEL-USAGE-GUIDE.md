# 模型使用指南（把模型接进来、跑起来）

> 面向：用 peasy-ai 跑模型的使用者。开发扩展见 [AI-DEV-GUIDE.md](AI-DEV-GUIDE.md)。
> 本文不写本机绝对路径：模型目录一律用环境变量或配置传入。
> 文中「实测」均标注时点，换机 / 换版后以现场复跑为准。

## 1. 五种 provider 怎么选

| provider | 形态 | 依赖 | 适用 | 不适用 |
|---|---|---|---|---|
| `mock` | 本地假模型 | 无 | 测试、CI | 任何真实输出 |
| `local_tiny` | 进程内 AICore（规则/记忆/马尔科夫/TextCNN） | 核心零依赖 | 离线兜底、轻量闲聊 | 认真生成 |
| `hf_local` | 进程内 HF 权重推理 | transformers + torch（可选 `[hf]` extra） | 本地 HF 目录或缓存 repo id；Instruct 走对话、Base 走续写 | 嵌入 / 重排 / 工具调用 |
| `ollama` | HTTP 调本机 ollama 服务 | 本机装有 ollama | 中大模型（qwen3:8b 等）、要嵌入 | 无 ollama 环境 |
| `openai_compat` | HTTP 调 OpenAI 兼容端点 | 网络 / API key | 远端大模型、自建服务（含 `peasy-ai serve` 自环） | 离线场景 |

路由层支持按成本 / 质量 / 延迟自动选 + 回退 + 熔断 + 预算（`models.router` 节点）。

## 2. hf_local：加载本地 HF 权重目录（1.15.0 起）

### 2.1 三步接入

```bash
# 1) 装可选依赖（一次性；体积大，不并入 [all]）
pip install 'peasy-ai[hf]'

# 2) 指定模型目录：环境变量或配置，二选一
#    ModelScope/HuggingFace 缓存的快照目录都行，只要里面有 config.json + *.safetensors + tokenizer
export PEASY_HF_MODEL_DIR="<本地 HF 模型目录>"

# 3) 对话
peasy-ai model probe hf_local
peasy-ai model chat --provider hf_local "用一句话介绍你自己"
```

配置写法（config v2，`models.providers` 节点）：

```json
{
  "models": {
    "providers": {
      "qwen": {
        "type": "hf_local",
        "enabled": true,
        "model_dir": "（也可留空，走 PEASY_HF_MODEL_DIR）",
        "device": "auto",
        "dtype": "auto",
        "max_new_tokens": 256
      }
    }
  }
}
```

| 配置项 | 默认 | 说明 |
|---|---|---|
| `model_dir` | env `PEASY_HF_MODEL_DIR` | HF 格式目录，必须含 `config.json` |
| `device` | `auto` | `auto`/`cpu`/`cuda`；auto 时有 CUDA 就上 |
| `dtype` | `auto` | 可强制 `bfloat16`/`float16`/`float32` |
| `max_new_tokens` | 256 | 单次生成上限（请求 `max_tokens` 可覆盖） |
| `trust_remote_code` | false | 除非信得过模型作者，别开 |
| `repo` | 不设 | 缓存里的 repo id（如 `qwen/Qwen2.5-0.5B`）；`model_dir` 为空时自动解析就绪快照 |
| `prompt_mode` | `auto` | `auto` / `chat` / `plain`；Base 权重设 `plain`，见 §2.1.1 |
| `top_k` / `repetition_penalty` | 不设 | 透传给 generate（Qwen 官方推荐 top_k 20 / rep 1.1） |

#### 2.1.1 Base 权重必须用 `plain`（重要）

**Qwen2.5-0.5B（Base）的 tokenizer 带 `chat_template`，但它不是对话模型。**
套模板后「1+1=几？只答数字。」会被续写成 `2+2=几？…` 一串新题
〔本机 @SIWPAN 2026-12-06 实测〕。`prompt_mode=plain` 只把最后一条 user
内容当续写前缀，同环境「1+1=」→ `2，2+2=4，…`（合理续写，但仍是底座，别当对话）。

判断手里是 Base 还是 Instruct：看 repo id 有无 `-Instruct`，或看快照目录名。
拿不准就先用 `plain`——Instruct 用 `plain` 会退化成续写，最坏是文风变差，不会胡说。

配置写法：

```json
{"models": {"providers": {"qwen_base": {
  "type": "hf_local", "repo": "qwen/Qwen2.5-0.5B",
  "prompt_mode": "plain", "device": "cpu", "max_new_tokens": 64
}}}}
```

其中 `repo` 从本地缓存自动解析（HF / ModelScope 双来源，跳过带 `.incomplete`
的残缺快照），也仍可直接写 `model_dir` 指向快照目录。

### 2.2 请求级参数

`chat` 支持 `temperature` / `top_p` / `max_tokens` / `seed` / `stop`（stop 串生成后截断）。
对话走模型的 chat template（Instruct 模型生效；裸底座退化逐行拼接）。

### 2.3 实测口径（2026-12-06 @SIWPAN）

| 项 | 结果 |
|---|---|
| tokenizer 兼容 | Qwen2.5-0.5B-Instruct 的 `tokenizer.json` 被 `quality.tokenizer.HFTokenizer` 直接加载，vocab 151643，中英编解码回环通过，**零改动** |
| 缺 transformers 降级 | `chat()` 报 `ProviderError` 并提示 `pip install 'peasy-ai[hf]'`，核心零依赖功能不受影响（测试 `tests/test_hf_local.py` 覆盖） |
| **真生成（GPU）** | 本机 Python 3.14 + torch 2.13.0+cu126 + transformers 5.15.1，CUDA 可用；chat（`temperature=0` 问 1+1 → `2`）与流式（TextIteratorStreamer 逐段）均通过；transformers 5.x `dtype` 参数已兼容（4.x 回退 `torch_dtype`），零弃用警告 |
| 环境区分 | 托管运行时（如 Agent 沙箱的内置 Python）与本机 Python 是**两个环境**——探测依赖时先确认目标解释器，别拿托管环境的 import 结果判断本机 |

### 2.4 本地缓存台账（1.16.0 起）

```bash
# 只读扫描 HF / ModelScope 缓存，输出 repo / 类型 / 体积 / 残缺标记
peasy-ai model cache
peasy-ai model cache --json --out                 # 完整 JSON（重定向到文件即台账）
peasy-ai model cache --ready-only                 # 只看就绪快照
peasy-ai model cache --repo qwen/Qwen2.5-0.5B     # 只看指定 repo
```

探测根走 `HF_HOME`（其下 `hub/`）与 `MODELSCOPE_CACHE`（其下 `models/`），
未设时走 `~/.cache` 标准位置，**不烤盘符**。带 `*.incomplete` 残留的快照一律
`ready=false`——本机 PDF-Extract-Kit-1.0 缓存〔@SIWPAN 2026-12-06〕实测 43 个
残留、16721MB，属「没下完」，不会被当成可用模型。切换来源标注只写
「HF / ModelScope」二选一，不混写。

### 2.5 边界（如实，2026-12-06 embed/rerank 翻页）

- **embed / rerank 已上线（A2，2026-12-06）**：`mode` 配置三态——`chat`（默认，生成式）/
  `embed`（Qwen3-Embedding 官方推理式：EOS 追加 + last-token 池化 + L2 归一）/ `rerank`
  （Qwen3-Reranker 单塔 yes/no 打分）。能力按 mode 如实上报，chat 模式仍拒绝 embed/rerank。
  GPU 实测（RTX 3060 / transformers 5.15.1）：1024 维向量、语义排序正确、rerank P(yes) 排序正确。
- 工具调用不提供；chat 模式的嵌入仍走 `ollama` / `openai_compat`（或换 `mode=embed` 节点）；
- 943MB 级权重**永不进 git**（`.gitignore` 口径），换机重下或走 ModelScope 缓存；
- 0.5B 级别模型生成质量有限：当「本地能跑的基线」，别跟远端大模型比文采。

## 3. 让模型对上号：路由与现役

```bash
peasy-ai model list                    # 看全部 provider 与能力
peasy-ai model probe <name>            # 探活
peasy-ai model chat --provider <name>  # 指定 provider 对话
peasy-ai config set models.default qwen   # 设现役（config v2）
```

回退链示例：`models.router.fallback = ["qwen", "local_tiny"]`——
hf_local 挂了自动落 AICore，服务不中断。

## 4. 把运行时当服务用

```bash
peasy-ai serve --host 127.0.0.1 --port 8765    # 需 features.server=true
```

- OpenAI 兼容端点：`/v1/chat/completions`（SSE 流式、断点续传）、`/v1/models`、`/v1/embeddings`；
- 任何 OpenAI SDK / curl 皆可调：`base_url=http://127.0.0.1:8765/v1`；
- 非回环地址无 token 拒绝启动（安全默认）。

agent 侧消费（零依赖 urllib，见 README「作为 agent 的 AI 运行时」节）：

```bash
agent ai "hello" --model local-tiny
agent tool call math_eval --args '{"expression":"12*12+1"}'
```

## 5. 质量判定模型（另一条路，别混）

对话模型（生成式）与质量判定模型（判别式）是两路：

- 质量模型由 ai-dacao 训练产出（金标 0.9062，2026-12-05 实测），落在训练仓
  `output/models/peasy/`（gitignore，他机重训）；
- 消费方式：`peasy-ai quality classify` / `quality train`，`quality.model_dir` 指向该目录；
- 训练侧见 ai-dacao `docs/TRAINING-GUIDE.md`。
