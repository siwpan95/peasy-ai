# 交接清单（peasy-ai）

> 口径：本文不写死盘符；路径占位符见
> `allin/docs/事实源/口径-路径占位符.md`（`<REPOS_ROOT>` / `<TOOLS>` 等）。

## 一、结论（2026-12-06）

- **12 层内核 + 插件/领域包已落地**；`agent` 通过标准 OpenAI 兼容端点消费本仓（`agent ai` 已实测）；
- **工具通道**：5 个内置工具（时间/数学/骰子/只读文件/HTTP GET）+ 审批令牌 `peasy1.*`
  绑定工具与参数、防重放（`agent tool` 对接已实测）；
- **模型面五 provider**：`mock` / `local_tiny` / **`hf_local`** / `ollama` / `openai_compat`；
  1.15.0 起 `hf_local` 支持本地 HF 权重进程内推理（Qwen2.5-0.5B-Instruct 即装即用）。

## 二、ModelScope 纳入 AI 开发进度（2026-12-06）

**ModelScope（魔搭社区，`modelscope.cn`）纳入模型/数据来源清单**——阿里系 AI 开源社区，
模型 / 数据集 / 创空间资源丰富。

接入口径：

- **`hf_local` 直接支持 ModelScope 的模型快照目录**（`config.json` + `*.safetensors` + tokenizer
  即可，见 `docs/MODEL-USAGE-GUIDE.md` §2）；
- 模型 / 数据集来源记录时标注「HF / ModelScope」二选一；
- 国内下载优先 ModelScope（比 HF 稳），远端生态优先 HF。

## 三、1.16.0 本地缓存接入（2026-12-06）

- `peasy-ai model cache`：只读扫描 `<HF_HOME>/hub` 与 `<MODELSCOPE_CACHE>/models`，
  逐快照输出 repo / 类型 / 体积 / `.incomplete` 残留 / `ready`；不烤盘符。
  〔本机 @SIWPAN 时点〕PDF-Extract-Kit-1.0 缓存 43 个残留 → `ready=false`。
- `hf_local` 新增 `repo`（缓存中 repo id，自动解析就绪快照）与 `prompt_mode`。
  **Base 权重必须 `plain`**：本机 `qwen/Qwen2.5-0.5B`（Base，tokenizer 带模板）
  套 chat template 实测把「1+1=几？」续写成新题；`plain` 下「1+1=」→ `2，2+2=4，…`。
- 跨仓口径：来源只写 HF / ModelScope 二选一；带数值的实测均标 @SIWPAN 时点。
