"""接口层：CLI / HTTP / OpenAI 兼容 / Web UI。

HTTP 走标准库（零依赖），入口是 ``ApiServer``；OpenAI 兼容映射在 ``openai_api``。
"""
