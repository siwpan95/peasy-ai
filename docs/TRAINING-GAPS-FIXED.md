# 三项训练缺口修复（2026-12-05）

对应 ai-dacao `docs/PEASY-对照-2026-12-05.md` §四「该补」1–3。

## 1. vocab_size 版本断言

- `TokenizerSpec` 新增可选 `vocab_size`（正整数），`to_dict/from_dict` 往返保留。
- `QualityService._ensure_loaded()` 在加载现役模型前调用
  `spec.assert_compatible(model_spec)`：两边都声明 vocab_size 且不等时抛
  `NoModelError`，而不是让旧权重静默生效。
- char 口径与历史模型（无该字段）视为「未声明、不校验」，不误报。
- 测试：`tests/test_quality_training_gaps.py::TestVocabSizeAssertion`（4 项）。

## 2. 续训 checkpoint（rng + epoch）

先纠个口径：本训练器是**纯 SGD，没有动量 m/v**。文档里照抄 torch 术语写
「optimizer 的 m/v」并不准确；真正能复现续训的是 **rng 状态 + epoch**，权重本来
就在 pkl 里。修的时候不假装存了不存在的东西。

- `MiniMLP.fit` 接受 `resume={"rng_state": ..., "epoch": n}`，恢复 rng 并从指定
  epoch 继续；`history["checkpoint"]` 给出可 JSON 化的 rng_state/epoch/step。
- `DenseLayer`/`MiniMLP` 支持注入 `RandomState`；默认仍用全局 `np.random`
  （旧行为不变），但**不把 `np.random` 模块存为实例属性**——模块不可 pickle，
  `model_store.save` 会炸。用 `_rng` + property 解决。
- `NeuralIntentClassifier.train(..., seed=...)` 可显式隔离训练随机流；
  `QualityService.train` 默认**不传 seed**（保持 ai-dacao 既有金标成绩），
  只有 config 显式给 `resume_seed` 才启用。
- 测试：`TestCheckpointAndLnV`（2 项，含「同一模型上续训与全程训练权重逐元素相等」）。

## 3. ln(V) 基线判据

- `MiniMLP.fit` 在 history 里给出 `ln_v / final_loss / loss_ratio / learned`。
- 判别式没有词表，这里把 V 类比为哈希特征维度（char/hybrid 的 256/266），
  作为「随机猜测基线」参照；这是类比不是等价，报告里必须写明口径。
- `QualityService.train` 的 `metrics` 与写入 meta 的字段带上这些值。
  `promote=never` 时 `model_store.save` 刻意不写 meta（候选不得改现役元数据），
  调用方晋级后自行补写。

## 回归证据

- `python -m unittest tests.test_quality tests.test_quality_training_gaps -q`
  → **Ran 33 tests，OK**（本机 @SIWPAN，Python 3.13.14）。
- ai-dacao 重训复验：在修复后的训练器上金标 accuracy 仍为 **0.9062**，
  未因改动降级。
- 中途抓到并修掉的真实回归：给每个候选单独播种会让金标 0.9062 → 0.8125，
  已回退为「默认沿用全局 rng」；存 `np.random` 模块导致 pickle 失败，
  已改为 `_rng` + property。两个坑都在测试/端到端复验里暴露，没有带到提交。
