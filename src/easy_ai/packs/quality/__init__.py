"""质量领域包：分类器、校准、模型注册、规则门。

原来散在 `easy_ai.ai.*` 里的判定件集中到这里，对外只承诺三件事：
``classify`` / ``route`` / ``review``。旧的 `easy_ai.ai.neural` 等路径保留别名，
但新代码只应 import 本包。
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from .backend import Decision, NativeBackend, PeasyBackend, route
from .calibration import apply_temperature, ece, fit_temperature
from .decision import ROLE_ACCEPT, ROLE_AUDIT, ROLE_NEGATIVE, decide
from .features import combine
from .linear import LinearTextClassifier
from .model_store import load_current, load_meta, rollback, save
from .neural import MiniMLP, NeuralIntentClassifier, check_numpy
from .rules import rule_signal

MANIFEST = {
    "name": "quality",
    "version": "1.0.0",
    "kind": "quality",
    "description": "文本质量判定：规则门 + 分类器 + 温度校准",
    "capabilities": ["classify", "route", "review"],
}


def review(
    text: str,
    *,
    classifier: Any = None,
    threshold: float = 0.6,
    accept: Optional[float] = None,
    escalate: Optional[float] = None,
) -> Dict[str, Any]:
    """统一入口：先规则门，再模型判定，最后给角色。

    返回 ``{label, confidence, role, action, rule_reject, reasons}``；
    没有分类器时只给规则结论（``action="escalate"``），不假装有模型判断。
    """
    signal = rule_signal(str(text))
    if signal.get("reject"):
        return {
            "label": "bad",
            "confidence": 0.0,
            "role": ROLE_NEGATIVE,
            "action": "reject",
            "rule_reject": True,
            "reasons": list(signal.get("reasons") or []),
        }

    if classifier is None:
        return {
            "label": "unknown",
            "confidence": 0.0,
            "role": ROLE_AUDIT,
            "action": "escalate",
            "rule_reject": False,
            "reasons": [],
        }

    label, confidence = classifier.classify(str(text))
    role = decide(label, float(confidence), threshold)
    decision = route(
        PeasyBackend(classifier),
        str(text),
        accept if accept is not None else 0.75,
        escalate if escalate is not None else 0.55,
    )
    return {
        "label": str(label),
        "confidence": round(float(confidence), 4),
        "role": role,
        "action": decision.action,
        "rule_reject": False,
        "reasons": [],
    }


__all__ = [
    "Decision",
    "LinearTextClassifier",
    "MANIFEST",
    "MiniMLP",
    "NativeBackend",
    "NeuralIntentClassifier",
    "PeasyBackend",
    "ROLE_ACCEPT",
    "ROLE_AUDIT",
    "ROLE_NEGATIVE",
    "apply_temperature",
    "check_numpy",
    "combine",
    "decide",
    "ece",
    "fit_temperature",
    "load_current",
    "load_meta",
    "review",
    "rollback",
    "route",
    "rule_signal",
    "save",
]
