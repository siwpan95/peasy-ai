# 质量服务契约 `peasy.quality.v1`

> 本文是 `docs/adr/0001-ai-dacao-integration.md` 的落地说明。
> 机器可读版本：`schema/quality.contract.json`（与代码同源，测试守着不漂移）、
> `schema/quality.manifest.schema.json`。

## 1. 一句话

**锁对象，不锁版本号。** ai-dacao 依赖的是这六个方法与三个数据结构，
不是 `easy_ai.ai.*` 的内部实现；进程内调用与 stdio 桥接共用同一套契约。

## 2. 方法表

| 方法 | 必填 | 可选 | 返回 | 用途 |
|---|---|---|---|---|
| `classify` | `text` | `model` | `label` / `confidence` / `model_version` | 单句分类（热路径） |
| `route` | `text` | `accept` / `escalate` | `action` / `label` / `confidence` / `backend` | 路由决策 |
| `review` | — | `rows` / `path` / `per_item` | `samples` / `counts` | 批量评审 |
| `select` | `archive` / `out` | `min_confidence` | `selected` / `counts` / `path` | 批量选样 |
| `train` | `dataset_ref` | `config` | `version` / `metrics` / `manifest` / `promoted` | 训练并择优 |
| `manifest` | — | — | `model_version` / `label_mode` / `labels` / `dataset_sha256` / `tokenizer` / `metrics` | 模型清单 |

`route` 的 `action` 取值：`fast_accept` / `review` / `escalate` / `reject`。
`review` 与 `select` 的 `counts` 含 `good` / `bad` / `accept` / `audit` / `negative` / `reject`。

## 3. 两个入口，一套行为

进程内（默认，热路径，无 IPC）：

```python
from easy_ai.quality import QualityService

quality = QualityService.from_config(config)
quality.classify("这段文本……")
```

跨进程（批量训练/评测、异构环境）：

```python
from easy_ai.quality import open_client

quality = open_client(transport="stdio")          # 起 python -m easy_ai quality serve
quality.classify("这段文本……")
```

命令行等价物：

```bash
peasy-ai quality contract
peasy-ai quality classify --text "……"
peasy-ai quality route --text "……"
peasy-ai quality review --path output/pipeline
peasy-ai quality select --archive output/pipeline --out output/selected
peasy-ai quality train --dataset data/train.jsonl --epochs 40
peasy-ai quality serve          # stdio JSON-RPC，一行一条
```

## 4. 三条不变量（测试守着）

1. **可复现**：同一模型、同一文本 → 完全相同的结果，跨进程亦然。
   多进程比对写在 `tests/test_quality.py::BridgeTests::test_stdio_bridge_matches_in_process`。
2. **同结构**：任何入口的返回都通过 `validate_response()`；缺字段即我方 bug。
3. **同异常**：桥接把 `error.data.code` 还原成同一类异常，
   所以 `except NoModelError` 在两种 transport 下都成立。

> 这条不变量抓出过一个真实缺陷：`ai/neural.py` 的 `forward()` 早期**无条件**启用
> dropout（0.1），导致同一输入两次推理结果不同（0.565 vs 0.516）。已改为
> `forward(x, training=False)`，只有训练时才 dropout。没有确定性，桥接比对毫无意义。

## 5. tokenizer spec

```json
{"schema": "peasy.quality.tokenizer/v1", "kind": "char"}
```

| kind | 说明 |
|---|---|
| `char` | 码位切分，零依赖，跨进程可复现（默认） |
| `file` | 逐行词表，行号即 id；配 `path` + `sha256`，加载时校验哈希 |
| `hf` / `custom` | 需要插件提供 `encode(text) -> list[int]`；未安装时抛 `TokenizerError`，不假装可用 |

**不再跨仓传 tokenizer 对象。** 训练保存时会把模型里的 `_tokenizer` 置空，
避免把别人的对象 pickle 进 peasy 的模型文件。

## 6. manifest

```json
{
  "schema": "peasy.quality.manifest/v1",
  "model_version": "20261204-224707",
  "label_mode": "quality",
  "labels": ["good", "bad"],
  "dataset_sha256": "2b0c…",
  "metrics": {"val_accuracy": 1.0, "test_accuracy": 0.5, "candidates": {"mlp:char": 0.5}},
  "tokenizer": {"schema": "peasy.quality.tokenizer/v1", "kind": "char"},
  "created_at": "20261204-224707",
  "model_sha256": "1d84…"
}
```

只描述事实，不携带模型对象。ai-dacao 之前直接读 `current.pkl`，现在改为读 manifest +
调用方法；模型文件本身不出 peasy 的模型目录。

## 7. 迁移 ai-dacao（P4 后的那一步）

改前：

```python
from easy_ai.ai.neural import NeuralIntentClassifier
from easy_ai.ai.model_store import load_current, load_meta
from easy_ai.ai.backend import PeasyBackend, route
reviewer = load_current(ROOT / "output" / "models" / "peasy", ROOT)
return route(PeasyBackend(reviewer), text, accept, escalate).__dict__
```

改后：

```python
from easy_ai.quality import QualityService
quality = QualityService(model_dir=str(ROOT / "output" / "models" / "peasy"))
return quality.route(text, accept, escalate)
```

依赖改为 `peasy-ai>=1.8,<2`；部署侧仍可用 lockfile 锁精确版本。
`easy_ai.ai.*` 旧路径保留至少一个 minor（P8 收口到 `packs/quality` 后再评估删除）。

## 8. 兼容规则

- `v1` 只允许「新增可选参数、新增响应字段」；
- 破坏性变更升 `v2`，`schema/quality.contract.json` 的 `contract` 字段随之变化；
- 未知**方法**报错，未知**参数**忽略（向前兼容），避免旧客户端因新字段被拒。

## 9. 已知边界

- 桥接只有 stdio；HTTP 属 P7 接口层，届时复用同一 `BridgeServer.dispatch`。
- `train` 依赖 numpy；纯部署环境只能推理，不能训练（`FeatureDisabled`，明确报错）。
- 模型仍是 pickle（`ai/model_store` 的既成格式）。安全性依赖模型目录可信，
  加载时会校验 `meta.json` 里的 sha256，并在 `load_current` 里检查目录归属。
- 契约只覆盖「质量判定」这一条业务线；RAG / 工具 / Agent 走 P7 的接口层，不塞进这里。
