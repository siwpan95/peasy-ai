"""模型后端契约：peasy 快筛，native 兜底。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Decision:
    action: str          # fast_accept / review / escalate
    label: str
    confidence: float
    backend: str


class PeasyBackend:
    name = "peasy"

    def __init__(self, classifier):
        self.classifier = classifier

    def available(self) -> bool:
        return self.classifier is not None

    def classify(self, text: str):
        return self.classifier.classify(text)


class NativeBackend:
    """原生多模态后端占位；未配置时明确不可用，不假装能跑。"""
    name = "native"

    def __init__(self, endpoint: str | None = None):
        import os
        self.endpoint = endpoint or os.environ.get("AI_DACAO_NATIVE_ENDPOINT")

    def available(self) -> bool:
        return bool(self.endpoint)

    def classify(self, text: str):
        raise RuntimeError("native 后端未配置；设置 AI_DACAO_NATIVE_ENDPOINT 后再启用")


def route(backend, text: str, accept: float = 0.75, escalate: float = 0.55) -> Decision:
    from .rules import rule_signal

    signal = rule_signal(text)
    if signal["reject"] and backend.name == "peasy":
        return Decision("reject", "bad", 0.0, backend.name)
    if not backend.available():
        return Decision("escalate", "unknown", 0.0, backend.name)
    label, confidence = backend.classify(text)
    if label == "good" and confidence >= accept:
        action = "fast_accept"
    elif confidence < escalate:
        action = "escalate"
    else:
        action = "review"
    return Decision(action, label, round(float(confidence), 3), backend.name)
