# 记忆层

## 工作记忆

WorkingMemory 按 system、task、recent、retrieved、tool、scratch 分区，按 token 预算压缩，钉住的条目不丢弃。

## 情景记忆

EpisodicMemory 记录发生过的事件，包含时间、参与者、显著度，时间线按创建时间倒序返回。

## 语义记忆

SemanticMemory 保存主语、谓语、宾语，带 valid_from 与 valid_to。同一主谓出现新值时旧事实失效但保留历史。

## 巩固

Consolidator 对情景记忆去重，对超过 decay_days 的语义事实按比例衰减置信度，不调用模型。

## 隐私

Privacy 支持导出、按条件删除、保留期清理；审计 JSONL 只记录选择条件，不记录记忆正文。
