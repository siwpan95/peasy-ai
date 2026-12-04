# 模型层

## Provider

内置四种 provider：mock 用于离线测试，local_tiny 包装现有 AICore，openai_compat 覆盖 OpenAI 兼容接口，ollama 使用原生 /api/chat。

## 路由

ModelRouter 支持 manual、cost_first、quality_first、latency_first、round_robin 五种策略，并按 fallback 链回退。

## 预算

Budget 限制单轮 token 与单日成本，超限抛出 BudgetExceeded；流式调用在结束后补记用量。

## 结构化输出

generate_json 优先使用原生 JSON Schema，provider 不支持时退化为提示词加解析，并允许一次修复环。

## 流式

openai_compat 解析 SSE 的 data 行，ollama 解析 NDJSON；两者都归一化为 ChatDelta。
