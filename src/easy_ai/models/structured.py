"""结构化输出：原生 JSON Schema → 提示词 + 解析 + 一次修复环。"""
from __future__ import annotations

import json
import re
from typing import Any, List

from ..kernel.errors import ProviderError
from .types import ChatRequest, Message

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(text: str) -> Any:
    if not text:
        raise ValueError("空输出")
    match = _FENCE.search(text)
    if match:
        text = match.group(1)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not starts:
        raise ValueError("输出中没有 JSON 对象或数组")
    start = min(starts)
    end = max(text.rfind("}"), text.rfind("]"))
    if end <= start:
        raise ValueError("JSON 边界不完整")
    return json.loads(text[start:end + 1])


def validate_basic(data: Any, schema: dict) -> List[str]:
    """只校验 type / required / properties / enum，够拦住大多数格式错误。"""
    errors: List[str] = []
    expected = schema.get("type")
    if expected:
        mapping = {
            "object": dict,
            "array": list,
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "null": type(None),
        }
        target = mapping.get(expected)
        if target and not isinstance(data, target):
            errors.append(f"类型应为 {expected}，实际 {type(data).__name__}")
            return errors
    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"取值必须是 {schema['enum']} 之一")
    if isinstance(data, dict):
        for key in schema.get("required", []):
            if key not in data:
                errors.append(f"缺少字段 {key}")
        for key, child in (schema.get("properties") or {}).items():
            if key in data:
                errors.extend(f"{key}.{error}" for error in validate_basic(data[key], child))
    if isinstance(data, list):
        item_schema = schema.get("items")
        if item_schema:
            for index, item in enumerate(data):
                errors.extend(f"[{index}].{error}" for error in validate_basic(item, item_schema))
    return errors


def generate_json(
    provider,
    schema: dict,
    messages: List[Message],
    *,
    model: str | None = None,
    temperature: float = 0.2,
    max_repair: int = 1,
) -> Any:
    """调用 provider 生成符合 schema 的 JSON；失败时最多修复 max_repair 次。"""
    caps = provider.capabilities()
    use_native = bool(caps.json_schema)
    base_messages = list(messages)
    if not use_native:
        base_messages.append(
            Message(
                role="system",
                content="只输出 JSON，不要解释或代码块。必须符合以下 JSON Schema：\n"
                + json.dumps(schema, ensure_ascii=False),
            )
        )
    current_messages = list(base_messages)
    response_format = (
        {"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}
        if use_native
        else None
    )
    last_text = ""
    last_errors: List[str] = []
    for attempt in range(max_repair + 1):
        request = ChatRequest(
            messages=current_messages,
            model=model,
            temperature=temperature,
            response_format=response_format,
        )
        response = provider.chat(request)
        last_text = response.message.content
        try:
               data = extract_json(last_text)
        except (ValueError, json.JSONDecodeError) as exc:
            last_errors = [f"JSON 解析失败：{exc}"]
        else:
            last_errors = validate_basic(data, schema)
            if not last_errors:
                return data
        if attempt >= max_repair:
            break
        current_messages = base_messages + [
            Message(role="assistant", content=last_text),
            Message(
                role="user",
                content="输出不符合要求：\n- "
                + "\n- ".join(last_errors)
                + "\n只返回修正后的 JSON。",
            ),
        ]
    raise ProviderError(
        "结构化输出校验失败：" + "; ".join(last_errors),
        details={"errors": last_errors, "last_text": last_text[:500]},
    )
