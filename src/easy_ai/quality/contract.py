"""`peasy.quality.v1` 契约：方法表、请求/响应校验、错误类型。

设计原则（与 ADR-0001 一致）：
- **契约版本独立于包版本**：`v1` 只允许「新增可选参数、新增响应字段」，
  破坏性变更必须升 `v2`，老调用方不会因为 peasy 升级 1.x → 1.8 而断；
- 方法名、必填参数、响应键在这里是**唯一事实源**，facade 与桥接都按它校验，
  所以「进程内」和「跨进程」不可能悄悄跑出两套语义；
- 未知参数不报错（向前兼容），但未知**方法**必须报错，避免拼错方法名静默成功。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..kernel.errors import PeasyError

CONTRACT = "peasy.quality.v1"
MANIFEST_SCHEMA = "peasy.quality.manifest/v1"
TOKENIZER_SCHEMA = "peasy.quality.tokenizer/v1"

COMPATIBILITY = "v1 只允许新增可选参数与响应字段；破坏性变更升 v2"


class QualityError(PeasyError):
    """质量服务的通用错误。"""

    code = "QUALITY_ERROR"
    http_status = 500


class NoModelError(QualityError):
    """模型目录里没有可用模型（或哈希校验失败）。"""

    code = "QUALITY_NO_MODEL"
    http_status = 409


class TokenizerError(QualityError):
    """tokenizer spec 不合法或无法加载。"""

    code = "QUALITY_TOKENIZER"
    http_status = 500


@dataclass(frozen=True)
class MethodSpec:
    name: str
    params: Sequence[str] = ()
    optional: Sequence[str] = ()
    result: Sequence[str] = ()
    summary: str = ""
    exclusive: Sequence[Sequence[str]] = field(default=())

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "method": self.name,
            "params": list(self.params),
            "optional": list(self.optional),
            "result": list(self.result),
            "summary": self.summary,
        }
        if self.exclusive:
            payload["exactly_one_of"] = [list(group) for group in self.exclusive]
        return payload


METHODS: Dict[str, MethodSpec] = {
    "classify": MethodSpec(
        name="classify",
        params=("text",),
        optional=("model",),
        result=("label", "confidence", "model_version"),
        summary="单句质量分类（热路径；无模型时报 QUALITY_NO_MODEL）",
    ),
    "route": MethodSpec(
        name="route",
        params=("text",),
        optional=("accept", "escalate"),
        result=("action", "label", "confidence", "backend"),
        summary="规则 + 模型的路由决策：fast_accept / review / escalate / reject",
    ),
    "review": MethodSpec(
        name="review",
        params=(),
        optional=("rows", "path", "per_item"),
        result=("samples", "counts"),
        summary="批量评审；rows 与 path 二选一，按标签与决策计数",
        exclusive=(("rows", "path"),),
    ),
    "select": MethodSpec(
        name="select",
        params=("archive", "out"),
        optional=("min_confidence",),
        result=("selected", "counts", "path"),
        summary="批量选样：规则拒绝 + 模型打分 + top 10% 提级，写 selected.jsonl",
    ),
    "train": MethodSpec(
        name="train",
        params=("dataset_ref",),
        optional=("config",),
        result=("version", "metrics", "manifest", "promoted"),
        summary="训练候选模型并按验证集择优；测试集劣于基线时不晋升",
    ),
    "manifest": MethodSpec(
        name="manifest",
        params=(),
        optional=(),
        result=("model_version", "label_mode", "labels", "dataset_sha256", "tokenizer", "metrics"),
        summary="当前模型清单（只读事实，不含模型对象）",
    ),
}

# 桥接允许前缀：`peasy.quality.classify` 与 `classify` 等价
PREFIXES = ("peasy.quality.", "quality.")


def normalize_method(name: str) -> str:
    text = str(name or "").strip()
    for prefix in PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def method_names() -> List[str]:
    return sorted(METHODS)


def contract_dict() -> Dict[str, Any]:
    return {
        "contract": CONTRACT,
        "manifest_schema": MANIFEST_SCHEMA,
        "tokenizer_schema": TOKENIZER_SCHEMA,
        "compatibility": COMPATIBILITY,
        "methods": [METHODS[name].to_dict() for name in method_names()],
    }


def validate_request(method: str, params: Optional[Mapping[str, Any]] = None) -> List[str]:
    name = normalize_method(method)
    spec = METHODS.get(name)
    if spec is None:
        return [f"未知方法：{method}；可用：{', '.join(method_names())}"]
    payload = dict(params or {})
    errors: List[str] = []
    for key in spec.params:
        if key not in payload or payload[key] is None:
            errors.append(f"{name} 缺少必填参数：{key}")
    for group in spec.exclusive:
        present = [key for key in group if payload.get(key) not in (None, "", [])]
        if len(present) != 1:
            errors.append(f"{name} 需要 {'/'.join(group)} 之一（当前 {present or '都未提供'}）")
    return errors


def validate_response(method: str, result: Optional[Mapping[str, Any]]) -> List[str]:
    name = normalize_method(method)
    spec = METHODS.get(name)
    if spec is None:
        return [f"未知方法：{method}"]
    if not isinstance(result, Mapping):
        return [f"{name} 的响应必须是对象"]
    missing = [key for key in spec.result if key not in result]
    return [f"{name} 响应缺少字段：{', '.join(missing)}"] if missing else []


def describe_methods() -> str:
    return "\n".join(f"{name}: {METHODS[name].summary}" for name in method_names())


__all__ = [
    "COMPATIBILITY",
    "CONTRACT",
    "MANIFEST_SCHEMA",
    "METHODS",
    "MethodSpec",
    "NoModelError",
    "QualityError",
    "TOKENIZER_SCHEMA",
    "TokenizerError",
    "contract_dict",
    "describe_methods",
    "method_names",
    "normalize_method",
    "validate_request",
    "validate_response",
]
