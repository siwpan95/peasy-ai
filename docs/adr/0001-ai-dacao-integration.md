# ADR 0001：ai-dacao 与 peasy-ai 的集成方式

- **状态**：已采纳（2026-12-04）；阶段 2「facade + 契约」已落地（1.8.0）
- **日期**：2026-12-04
- **决策者**：siwpan
- **相关**：`PLAN.md` §3 / §15、`ai-dacao/pyproject.toml`、
  `ai-dacao/stack/services/peasy_service.py`

## 1. 背景（实测）

| 事实 | 证据 |
|---|---|
| ai-dacao 精确锁版本 | `pyproject.toml`：`peasy = ["peasy-ai==1.1.0"]` |
| 直接 import 内部模块 | `easy_ai.ai.neural` / `ai.backend` / `ai.model_store` / `ai.decision` / `ai.rules` |
| token 以 Python 对象传递 | `NeuralIntentClassifier(..., tokenizer=tokenizer)`，tokenizer 来自 `paixu.textgen` |
| 数据以文件交换 | `output/models/peasy/`、`output/pipeline/selected.jsonl`、`output/labels/quality.jsonl`、`data/train.jsonl` |
| 发布节奏不同 | peasy-ai 正在 1.2 → 2.0；ai-dacao 0.1.0 |

peasy-ai 2.0 会把上述 `ai/*` 判定模块迁到 `packs/quality/`，
旧路径只保留别名。继续直接 import 私有模块，等于把 ai-dacao 绑在 1.1.0 的内部结构上。

## 2. 问题

ai-dacao 应该：

- **A**：继续精确锁版本、进程内 import；
- **B**：改成桥接（子进程/HTTP），数据与 token 通过协议互通；
- **C**：契约优先——进程内热路径 + 可选桥接 + 版本范围。

## 3. 决策

**选 C。**

- **进程内**保留给逐句分类/评审的热路径；
- **桥接**用于跨进程、远程、批量训练/评测，以及 RAG/工具/Agent 等新能力；
- 两者共用同一套 **`peasy.quality.v1` 契约**；
- ai-dacao 的依赖从「精确版本」升级为「契约 + 版本范围」。

一句话：**不是「锁版本 vs 桥接」二选一，而是把锁的对象从版本号换成契约。**

## 4. 理由

| # | 理由 |
|---|---|
| 1 | 热路径是逐句分类；每次 IPC 加 1–3ms 与进程管理/错误处理，收益低 |
| 2 | 真正的耦合不是「进程内」，而是「私有模块 + 精确锁版本」 |
| 3 | P8 迁移 `packs/quality` 后，私有 import 会变成技术债；契约层可解 |
| 4 | RAG/工具/Agent 适合独立进程，不必塞进 ai-dacao |
| 5 | 数据/token 不需要共享 Python 对象：manifest + tokenizer spec 足够 |

## 5. 契约

### 5.1 质量服务 v1（进程内 facade 与桥接同一套方法）

```text
classify(text, model?)            -> {label, confidence, model_version}
route(text, accept?, escalate?)   -> {action, label, confidence, backend}
review(rows | path)               -> {counts, per_item?}
select(archive, out, min_conf)    -> {selected, counts, path}
train(dataset_ref, config)        -> {version, metrics, manifest}
manifest()                        -> {model_version, dataset_sha256, tokenizer, labels}
```

- 进程内：`easy_ai.quality`（P8 提供）。
- 桥接：JSON-RPC 2.0 over stdio（默认，不占端口）；HTTP 可选；一请求一批。
- 大文件只传路径 + sha256，不内联。

### 5.2 数据 manifest

```json
{
  "schema": "peasy.quality.manifest/v1",
  "model_version": "20261204-170144",
  "label_mode": "quality",
  "labels": ["good", "bad"],
  "dataset_sha256": "…",
  "metrics": {"val_accuracy": 0.925, "test_accuracy": 0.9},
  "tokenizer": {"kind": "hf", "name": "deepseek-r1-1.5b", "sha256": "…"},
  "created_at": "2026-12-04T17:01:44Z"
}
```

### 5.3 tokenizer spec

```json
{"kind": "hf", "name": "deepseek-r1-1.5b", "path": "…", "sha256": "…"}
```

- 不再跨仓传 tokenizer 对象；传 spec，由 peasy 自行加载。
- 若 ai-dacao 的 tokenizer 不可替代，提供 `kind: "custom"` + 本地插件名，
  peasy 通过 entry point 加载；接口只要求 `encode(text) -> list[int]`。
- 用量 token（LLM 计费）走 `Usage` JSON：`prompt_tokens / completion_tokens / cost`。

### 5.4 兼容别名

peasy-ai 2.0 保留 `easy_ai.ai.*` 旧路径至少一个 minor；
ai-dacao 在 P8 前继续可用，但新代码只允许 import `easy_ai.quality`。

## 6. 迁移步骤

| 阶段 | 动作 |
|---|---|
| 现在 | ai-dacao 保持 `==1.1.0`；补一条 contract smoke（status / route / train / manifest） |
| P4 后 | peasy-ai 发布 `easy_ai.quality` facade + JSON Schema；ai-dacao 改 import，锁 `>=1.4,<2` |
| P8 后 | `packs/quality` 为唯一实现，`ai/*` 只做别名；ai-dacao 删除私有 import |
| 需要时 | 启用桥接（stdio JSON-RPC），业务代码不改，只换 transport |

## 7. 不做什么

- 不跨仓共享 Python 对象（tokenizer、模型实例、pickle）。
- 不让 ai-dacao 直接读 peasy 的 `current.pkl`；只读 manifest，经 API 取结果。
- 不为桥接引入消息队列、服务发现、容器编排。
- 不在 ai-dacao 内复制 peasy 的判定逻辑。

## 8. 风险与缓解

| 风险 | 缓解 |
|---|---|
| facade 覆盖不全，ai-dacao 仍需私有 import | P4 前先做 contract smoke，列出缺口再定 facade |
| tokenizer spec 与本地对象行为不一致 | 同一批样本双跑，token 序列逐条比对 |
| 桥接延迟/超时 | 只用于批量/非热路径；默认 stdio；超时与重试显式配置 |
| 版本范围引入不兼容 | 契约版本 `v1` 独立于包版本；破坏性变更升 `v2` |
| ai-dacao 停留在 1.1.0 错过修复 | 季度复查；安全修复走 backport 或强制升级 |

## 9. 落地记录（2026-12-04，1.8.0）

| 项 | 落地 |
|---|---|
| 契约 | `peasy.quality.v1`，六个方法；`schema/quality.contract.json` 与代码同源（测试守着） |
| 进程内 | `easy_ai.quality.QualityService`，热路径，模型只加载一次 |
| 桥接 | `easy_ai.quality.open_client(transport="stdio")`；`peasy-ai quality serve` |
| manifest | `peasy.quality.manifest/v1`；不再传模型对象或 tokenizer 实例 |
| tokenizer | spec（`char` / `file` / `hf` / `custom`），`file` 校验 sha256 |
| CLI | `quality`：contract / manifest / classify / route / review / select / train / serve |
| 一致性 | 跨进程与进程内的 classify 结果逐字段相等（含 confidence），有测试守着 |

**顺带修掉的真实缺陷**：`ai/neural.py` 的 `forward()` 早期无条件启用 dropout(0.1)，
同一输入两次推理得到不同置信度（0.565 / 0.516）。已改为只在 `training=True` 时 dropout。
这条缺陷正是「确定性」不变量逼出来的——没有它，桥接与进程内永远对不上。

下一步（未做）：ai-dacao 侧改 import 与版本范围，属另一仓改动；本仓只提供契约与实现。

## 10. 结论

- **短期**：继续锁 `1.1.0` 是安全的，但必须补 contract smoke，不能再扩大私有 import。
- **中期**：把 ai-dacao 的依赖改为 `peasy-ai>=1.4,<2` + `easy_ai.quality` facade。
- **长期**：桥接只作为 transport，契约不变；热路径仍进程内。
