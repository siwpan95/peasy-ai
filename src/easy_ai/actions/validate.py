"""参数校验：JSON Schema 的最小子集。

只覆盖工具参数真正用得到的部分：``type`` / ``required`` / ``properties`` /
``enum`` / 数值与长度边界 / ``additionalProperties``。刻意不引入 jsonschema 依赖，
也不假装支持 ``$ref`` / ``oneOf`` —— 遇到未知关键字直接忽略，行为可预期。
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def _check_type(name: str, value: Any, expected: str) -> List[str]:
    check = _TYPE_CHECKS.get(expected)
    if check is None:
        return []
    if check(value):
        return []
    return [f"参数 {name} 应为 {expected}，实际为 {type(value).__name__}"]


def validate_args(schema: Mapping[str, Any] | None, args: Mapping[str, Any] | None) -> List[str]:
    """返回错误文案列表；空列表表示通过。"""
    schema = schema or {}
    args = dict(args or {})
    errors: List[str] = []
    if not isinstance(schema, Mapping):
        return ["参数 schema 不是对象"]

    expected = schema.get("type")
    if expected and expected != "object":
        errors.extend(_check_type("(root)", args, str(expected)))
        return errors

    properties = schema.get("properties") or {}
    if not isinstance(properties, Mapping):
        properties = {}

    for name in schema.get("required") or []:
        if name not in args:
            errors.append(f"缺少必填参数：{name}")

    for name, value in args.items():
        spec = properties.get(name)
        if not isinstance(spec, Mapping):
            if schema.get("additionalProperties") is False:
                errors.append(f"不接受的参数：{name}")
            continue
        type_name = spec.get("type")
        if isinstance(type_name, list):
            if not any(_TYPE_CHECKS.get(item, lambda _v: True)(value) for item in type_name):
                errors.append(f"参数 {name} 类型应为 {'/'.join(map(str, type_name))}")
        elif type_name:
            errors.extend(_check_type(name, value, str(type_name)))

        enum = spec.get("enum")
        if isinstance(enum, list) and value not in enum:
            errors.append(f"参数 {name} 必须是 {enum} 之一")

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in spec and value < spec["minimum"]:
                errors.append(f"参数 {name} 不能小于 {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                errors.append(f"参数 {name} 不能大于 {spec['maximum']}")
        if isinstance(value, str):
            if "maxLength" in spec and len(value) > spec["maxLength"]:
                errors.append(f"参数 {name} 长度不能超过 {spec['maxLength']}")
            if spec.get("minLength") and len(value) < spec["minLength"]:
                errors.append(f"参数 {name} 长度不能小于 {spec['minLength']}")
        if isinstance(value, list) and "maxItems" in spec and len(value) > spec["maxItems"]:
            errors.append(f"参数 {name} 最多 {spec['maxItems']} 项")

    return errors


__all__ = ["validate_args"]
