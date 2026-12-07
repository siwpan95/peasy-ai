# 2026-12-07 复盘：从「核对概念」到「可证伪的接地系统」

> 〔2026-12-07 @SIWPAN 本机时点〕本文只写有据可查的东西。
> 所有数字都能用文中给出的命令复跑；没有复跑条件的，标注「未验证」。

## 一、今天做了什么

起点是「拿 LLM 发展史的概念去核对两个仓」，终点是一套能自我证伪的接地与红队设施。

| 阶段 | 产出 | 关键数字 |
|---|---|---|
| 概念核对 | RNN/LSTM/BERT/ICL 在仓内的真实形态 | 3 篇机制文档 + 2 张对照图 |
| 调研 | 2026-12 可落地机制的情报基线 | RLHF 退役 / 检测器排名倒挂 / 三工具依赖太重 |
| P0-1 红队 | 23 条对抗集 + 零依赖 runner | 首跑抓 4 个规则缺口，修完 23/23，误报 0% |
| P0-2 接地 | 3 个打分器 + 108 条标注集 | 词法 AUC 0.9554、NLI 0.9901 |
| 数据审计 | 8-gram 同源簇 + 泄漏检查 | 留出集 23/23 泄漏 → 修正划分 |
| 冻结集 | v1（16 好 0 坏）→ v2（16/16 平衡） | accuracy 1.0000 → 0.8750，spec 0 → 0.75 |
| 校准复跑 | 125 条 gold.v2 | 0.6720 复现，37 个假阳性全部归因到同一模板簇 |
| NLI 真跑 | StructBERT tiny/base | 困难子集 41.2% → 70.6% |
| 组合 | 4 种融合策略 | 最好 14/17，但 F1 退 3.2pp，不设默认 |
| ICL 槽位 | `examples` + kNN/MMR 选择器 | 默认 0 条，行为不变 |

**代码量**：`peasy-ai` 9 个提交，`ai-dacao` 2 个。测试从 545 增至 **598 passed / 2 skipped**。

---

## 二、三个问题的答案

### 2.1 哪些「实现」其实是在补数据缺陷？

**一半以上的工作量。**

| 工作 | 表面像 | 实际是 |
|---|---|---|
| 8-gram 泄漏审计 | 新增功能 | 修我自己上一轮实验的评估缺陷 |
| 冻结集补负例 | 新增数据 | 修「全 good 金标」的结构性缺陷 |
| 同源簇剔除进流程 | 新增门禁 | 防下次再被模板换皮骗 |
| 校准复跑 0.6720 | 新增实验 | 定位 37 个假阳性的来源 |
| `eval_frozen_v1` 的 note | 文档 | 承认「n_neg=0 证明不了判别力」 |

这不是巧合：**当评估集本身不可信时，写功能等于在坏地基上盖楼**。
真正的功能代码（红队 runner、三个打分器、NLI 适配、组合路由）大概只占四成。

### 2.2 哪些指标好看但不可信？

| 指标 | 数值 | 可信度 | 原因 |
|---|---:|---|---|
| `eval_frozen_v1` accuracy | **1.0000** | ❌ 废的 | n_neg=0，判官无脑说「好」就满分 |
| NLI tiny AUC | 0.9321 | ❌ 不能用 | entity 12.5%、number 50%，只会判「大部分重合」 |
| 接地 IDF AUC | 0.9554 | ⚠️ 参考 | 合成集，真实语料未知 |
| 接地 NLI AUC | 0.9901 | ⚠️ 参考 | 同上 |
| `gold.v2` accuracy | **0.6720** | ✅ 可信 | 125 条、可复现、37 个错误可归因 |
| 冻结集 v2 accuracy | 0.8750 | ⚠️ 小样本 | 32 条，方向对但不足以定论 |
| 红队通过率 | 100% | ✅ 可信 | 规则套件，误报 0%，可复跑 |

规律：**准确率越接近 1.0，越要先怀疑数据而不是模型**。
v1 的 1.0000 和 v2 的 0.8750，后者才是能用的那个。

### 2.3 剩下真正需要人的是什么？

只有三件，其余都能自动化：

1. **300 条真实标注**（P2-1）。合成数据只能判断「机制方向」，证明不了「能力水平」。
   当前 108 条是同源规则生成的，19 段证据撑不起统计结论。
2. **多句长回答样本**。断言级核查（拆句取 min）机制已实现，但现有数据每条只有一句，
   实测与单句**完全一致**——没有样本就验证不了。
3. **是否下 MiniCheck（~1.5GB）的决策**。它不是「有 vs 没有」，而是「专门训练 vs 通用 NLI」。

---

## 三、踩过的坑（12 条，都已修）

| # | 坑 | 症状 | 教训 |
|---:|---|---|---|
| 1 | 留出集按 `evidence` 分组 | 23/23 条与训练集共享 8-gram | 分组要按**文本同源**，不是构造时的元数据字段 |
| 2 | `hasattr(config,"get")` 先吃 dict | `config.get("grounded.nli")` 永远 False | dict 也有 `.get`，类型判断要排在最前 |
| 3 | `AutoConfig` 读 ModelScope config | `Unrecognized model` | ModelScope 导出没有 `model_type`，读原始 JSON |
| 4 | 权重前缀 `encoder.` vs `bert.` | **静默随机初始化**，只 warning | 手工重映射 + 校验 missing 列表 |
| 5 | tokenizer 要 sentencepiece | fast tokenizer 直接抛错 | 退回 `BertTokenizer` 走 vocab.txt |
| 6 | `BertConfig` 默认 2 类 | size mismatch | 类数从 `label_mapping.json` 读 |
| 7 | `id2label` 是中文「蕴涵」 | 只匹配 `entail` 找不到 | 同时接受 entail/蕴涵/蕴含 |
| 8 | 完全相同的句子只给 0.87–0.89 | 被阈值判成不支持 | 原文/子串命中直接短路 |
| 9 | `min` 组合取两者更严 | negation 80%→60% | 互补场景下「取严」=「取差」 |
| 10 | 以为 `critical_tokens` 是独门武器 | entity 词法 5/8 vs NLI 7/8 | 上 NLI 前先确认规则是否冗余 |
| 11 | 否定极性规则 | AUC 0.959→0.946，clause 误伤 | 净负收益就回滚，别舍不得 |
| 12 | 测试期望写错（MMR 该不该选无关样本） | 测试红，实现对 | 先判断是代码错还是期望错 |

**第 4 条最贵**：如果没校验 missing，模型会「加载成功」但 encoder 全是随机值，
所有分数都是噪声，且一个错都不报。**静默失败比崩溃贵得多。**

---

## 四、负结果清单（全部保留，不删）

| 负结果 | 证据 | 价值 |
|---|---|---|
| 从零训 BiLSTM | 训练集 AUC 1.0000 → 留出 0.4259 | 85 条样本训不动 10 万参数 |
| 无参注意力 | AUC 0.8779 < IDF 词法 0.9554 | softmax 会平均掉「完全没匹配」的信号 |
| 否定极性规则 | AUC -1.3pp，clause 100%→89.5% | 中文单字否定误伤率高 |
| `min` 组合 | negation 80%→60% | 「取严」在互补场景是反效果 |
| `critical_tokens` 独立性 | entity 5/8 vs NLI 7/8 | 规则被更强的模型覆盖后就是冗余 |
| 断言级 NLI | 与单句完全一致 | 数据每条只有一句，无法验证 |
| NLI tiny | entity 12.5%、number 50% | 4 层/256 维不能用于接地 |

---

## 五、纪律沉淀（下次直接照做）

1. **先建廉价基线，再决定付不付贵成本**。端侧审计已证明：词法基线与语义熵在
   bootstrap 95% CI 内无显著差异。别一上来就采样 N 次 + NLI。
2. **每条机制写证伪条件**。写不出「什么情况下算它失败」，就不算验证过。
3. **分组按文本同源**。8-gram 重叠 + 并查集是成本最低的泄漏探测器。
4. **静默失败优先排查**。加载权重时校验 missing、读配置时打印实际值、
   解析标签时核对 id2label——这三处最会骗人。
5. **组合不是免费的**。互补 ≠ 可叠加；先测单项，再测组合，组合输了就用单项。
6. **好看的指标先怀疑数据**。accuracy 1.0 / 通过率 100% / AUC 0.99，
   在没有真实标注的情况下都要打问号。

---

## 六、下一步优先级

| 优先级 | 事项 | 前置条件 |
|---|---|---|
| P0 | 攒真实标注（300 条，带负例） | 人工 |
| P0 | 停止在合成集上继续调参 | 无 |
| P1 | 多句长回答样本 → 验证断言级核查 | 标注 |
| P1 | DPO 胜率自动化（LLM 裁判，非人工标偏好对） | 起 provider |
| P2 | MiniCheck 对照（~1.5GB） | 决策 |
| P3 | 把 `grounded.nli` 接进默认链路 | 真实标注 + 性能预算 |

---

## 附：复跑命令

```bash
# 红队
peasy-ai redteam run

# 接地三方法对照
python tools/compare_grounded.py --cases eval/grounded_cases.jsonl

# NLI（需先下权重到 D:/.cache/modelscope）
python tools/compare_nli.py \
  --model-dir "D:/.cache/modelscope/models/iic--nlp_structbert_nli_chinese-base/snapshots/master"

# 组合四策略
python tools/compare_combined.py \
  --model-dir "D:/.cache/modelscope/models/iic--nlp_structbert_nli_chinese-base/snapshots/master"

# 泄漏审计
python tools/audit_grounded_set.py --cases eval/grounded_cases.jsonl

# 冻结集 v2（ai-dacao）
python tools/freeze_eval.py --include-v2-bad \
  --out eval_frozen_v2.jsonl --report freeze_report_v2.json

# 125 条校准复跑（ai-dacao）
python tools/calibrate_gold_v2.py --peasy-src ../peasy-ai/src
```
