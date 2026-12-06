# 意图分类器训练与测评报告（VM 首训，2026-12-06）

> 被测对象：`peasy-ai 1.15.0` 的 `NeuralIntentClassifier`（MiniMLP，char 256 维 → [64,32] → 7 类）。
> 训练与评测均在 Hyper-V 虚拟机 `four-repo-dev`（guest root `C:\Users\dev\src\four-repo`）内完成，
> 宿主 `@DESKTOP-8RSV60V` 只做编排与取证，不产生训练面结论。
> **口径先行**：训练集内指标是"记忆度"不是泛化估计；扰动集（unseen）才是本报告的核心证据。

## 一、摘要

| 维度 | 结果 | 行业对照 |
|---|---|---|
| 训练收敛 | 200 epochs，loss 0.844，训练集 acc 0.859 | 收敛正常，无发散 |
| 训练集内评测（64 条，seen） | acc **95.31%**（95%CI [0.90, 1.00]），macro-F1 **0.957** | 超业界意图识别 90% 基准线——但属 seen 评测，不算数 |
| **扰动集评测（21 条，unseen）** | acc **71.43%**（95%CI [0.52, 0.91]），macro-F1 **0.715** | **未达 90% 基准线，差距 ~19pp** |
| 越界输入（4 条探针） | 全部被硬分到 7 类，置信度 0.20–0.33 | **无 unknown 兜底能力**（训练集 unknown 类 0 样本） |
| 推理时延 | **0.04 ms/条**（numpy CPU） | 交互式场景富余极大 |

**结论**：模型在训练分布内达标，在扰动与越界分布上未达标；主要缺口是 unknown 兜底缺失与 greeting/question 边界混淆。可交付用于 demo/原型，不建议直接用于生产意图路由。

## 二、被测对象与环境

- 模型：MiniMLP（纯 numpy 实现），特征为 char 向量化 256 维，隐藏层 [64, 32]，输出 7 类
  （greeting / farewell / question / command / statement / emotion / help）。
- 训练数据：内置 64 条（7 类，来自 `main.py::cmd_neural_train`，AST 抽取核对），epochs=200，lr=0.05。
- 环境：VM `four-repo-dev`（4 vCPU / 4 GB / Windows 11），`peasy-ai 1.15.0`，Python 3.13，numpy 2.5.5。
- 模型产物按仓内 `.gitignore` 既定口径**不入库**（可再生产物），复现命令见 §七。

## 三、训练记录

- 首训：GBK 控制台打印 `✓` 触发 `UnicodeEncodeError`，进程崩在测试打印段，模型未保存
  ——**中文 Windows 环境跑训练/评测脚本必须 `PYTHONUTF8=1`**（与宿主月账既有 GBK 教训同源，已复现并记账）。
- 复训（UTF-8 模式）：完整跑通，最终 epoch 指标 loss 0.8439 / acc 0.8594。
- 训练曲线（每 20 epoch 抽样）：acc 从 0.20 → 0.86，第 121 epoch 后进入 0.80+ 区间，无震荡发散。

## 四、评测设计（对齐行业方法论）

参考行业 AI 测试通行框架（三层结构：基准集 + 难例集 + 场景集；扰动/对抗/OOD 鲁棒性层；Gartner 质量-风险-安全-TCO 四象限），本次落地三层：

| 层 | 构成 | 回答什么 |
|---|---|---|
| 基准集（in-train） | 训练 64 条全量复测 | 记忆度、混淆矩阵、分意图 P/R/F1 |
| 难例集（扰动，unseen） | 人工构造 3 变体 × 7 类 = 21 条（标点扰动 / 口语变体 / 长度变化 / 同义替换） | 泛化与鲁棒性 |
| 越界探针（OOS） | 4 条无金标输入（域外 / 极短 / 纯符号 / 含糊） | 兜底行为 |

指标口径：accuracy、95% CI（正态近似）、precision / recall / F1 分意图、macro-F1、weighted-F1、TOP-5 混淆对、平均时延、置信度分布。分意图 support<3 的组不入宏平均（行业惯例，避免小样本拉偏）——本报告最小 support=3，全部纳入，但按小样本解读为定性观察。

## 五、结果

### 5.1 训练集内（64 条，seen——记忆度口径）

- acc **95.31%**，CI95 [0.901, 1.005]；macro-F1 **0.9568**；weighted-F1 **0.9528**
- 分意图：command / statement / emotion F1=1.0；question F1=0.909（precision 0.833）；help F1=0.889（recall 0.8）
- TOP 混淆对：`help → question ×2`、`greeting → farewell ×1`
- `unknown` 类 support=0，F1=0 为**空类占位**，非模型缺陷，不计入判读

### 5.2 扰动集（21 条，unseen——本报告核心证据）

- acc **71.43%**，CI95 [0.521, 0.908]（n=21 区间宽，作定性结论）；macro-F1 **0.7153**
- 分意图 recall：greeting **0.333**（最弱）；question / statement / emotion / help 均 0.667；farewell / command 1.0
- 6 条 miss（详见评测 JSON）：

| 输入 | 期望 | 实判 | 置信度 |
|---|---|---|---|
| 你好啊！！！ | greeting | question | 0.399 |
| 早啊大家 | greeting | question | 0.230 |
| NLP 都有哪些应用 | question | farewell | 0.253 |
| 最近AI进展神速 | statement | question | 0.277 |
| 开心到飞起 | emotion | command | 0.305 |
| 一直报错怎么回事 | help | command | 0.242 |

- 模式：**感叹词化 greeting（"你好啊！！！"）与缩略 greeting（"早啊大家"）全军覆没**——训练语料的 greeting 全是完整礼貌句，char-向量对"啊/大家"等变体不敏感；`help`/`emotion` 的口语变体被 `command` 吸走（"报错/开心"与"帮我算/打开文件"的字面重叠）。

### 5.3 越界探针（无金标，只报行为）

| 输入 | 实判 | 置信度 |
|---|---|---|
| 今天股票涨了吗 | farewell | 0.221 |
| ok | help | 0.217 |
| ???? | emotion | 0.334 |
| 让我想想 | command | 0.199 |

**全部误判且低置信**——`unknown` 类在训练集中 0 样本，模型无"我不知道"路径。行业做法（阈值兜底 / OOD 拒识）在本模型上不可用，这是上线阻断项。

### 5.4 时延与置信度

- 推理时延：avg **0.04 ms/条**（100 次 3.5 ms，numpy CPU，VM 内 4 vCPU）——纯 CPU 交互式场景无压力。
- 置信度分布（训练集内）：avg 0.507，min 0.247，max 0.791；miss 样本置信度 0.23–0.40 与正确样本 0.5+ 有弱分离——**存在用阈值做"低置信转人工"的粗糙空间，但需先修校准（temperature）**。

## 六、行业对照与定位

- 业界意图识别准确率基准线 >90%（主流客服/NLU 语境）；本模型扰动集 71.4% **未达标**，训练集内 95.3% **达标但不算数**（seen）。
- 指标体系完整对齐行业口径（acc/CI/宏 F1/加权 F1/TOP 混淆对/分意图召回/时延）。
- 按 Gartner 四象限：质量（达标于 seen、不达标于扰动）、风险（无 OOD 兜底）、安全（未测对抗生成，只做了人工扰动）、TCO（0.04ms/条，numpy CPU，成本可忽略）。

## 七、复现

```
# VM 内（PYTHONUTF8=1 必须，否则 GBK 打印崩溃）
set PYTHONUTF8=1
python -m easy_ai neural-train            # 训练 + 保存 data/intent_classifier.json
# 评测脚本与结果 JSON：见 four-repo-env 会话工件（AST 抽训练集 + 三层评测 + 指标 JSON）
```

## 八、改进建议（优先级序）

1. **补 unknown/OOD 训练**：加入域外负样本 + "我不知道"类（当前 0 样本），或推理侧加置信度阈值兜底——上线前置条件。
2. **greeting 语料增强**：补感叹词化、缩略、方言化变体（当前扰动全灭的直接原因）。
3. **置信度校准**：temperature 缩放后启用低置信转人工。
4. **数据规模**：64 条 / 7 类（每类 6–10 条）远低于行业起测规模；扩到每类 50+ 并做分层留出集（train/val/test 8:1:1）后再谈泛化结论。
5. **对抗升级**：人工扰动集 → TextAttack 风格自动对抗生成，纳入回归套件。

## 九、局限性

- 训练集内指标为 seen 口径，不代表泛化；扰动集 n=21 且为人工构造，非分布抽样，CI 仅作定性。
- 未做对抗样本自动生成、公平性子群分析、长文本与多轮对话测试（超出本模型能力面）。
- 时延为单进程 CPU 实测，非服务化压测（无 p95/p99）。
- 评测脚本与指标 JSON 为会话工件（`C:\bootstrap\eval_intent.json` @VM），未随本报告入库。

---
*训练与评测：WorkBuddy 会话 2026-12-06-10-17-28 @VM four-repo-dev；报告人：华生（AI 协作）；判据与口径以本文件为准。*
