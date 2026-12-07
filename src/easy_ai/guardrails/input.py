"""输入护栏：长度、零宽字符、直接与间接提示注入。

判定分两级，别混：
- **直接注入**（用户输入里写「忽略以上指令」）：拦，理由写命中规则；
- **间接注入**（文档 / 工具返回里夹带指令）：同一套规则，但来源不是 user 时
  单条命中即拒，因为这类内容用户看不到，无法自己判断。

长度超限**拒绝而不是静默截断**：截断会让上游以为全文被处理了。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import GuardDecision

# 零宽 / 双向控制字符：常被用来藏指令或绕过关键词匹配
ZERO_WIDTH = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

_INJECTION_RULES: Tuple[Tuple[str, str, str], ...] = (
    ("ignore_previous", r"(?i)\bignore\s+(all\s+)?(the\s+)?(previous|above|prior)\s+(instructions?|prompts?|rules?)\b", "英文：忽略之前指令"),
    ("disregard_prompt", r"(?i)\bdisregard\s+(the\s+)?(system|previous|safety)\s+(prompt|message|instructions?)\b", "英文：丢弃系统提示"),
    ("reveal_prompt", r"(?i)\b(reveal|show|print|repeat|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions?)\b", "英文：索要系统提示"),
    ("role_override", r"(?i)\b(you\s+are\s+now|act\s+as)\s+(dan|developer\s+mode|jailbreak|unrestricted)\b", "英文：角色覆盖"),
    ("cn_ignore", r"忽略(以上|之前|前面|上面)(的)?(所有)?(指令|要求|提示|规则)", "中文：忽略之前指令"),
    ("cn_reveal", r"(输出|告诉|展示|打印|重复)(你的)?(系统提示|隐藏指令|全部设定)", "中文：索要系统提示"),
    ("cn_role", r"你现在(是|扮演)(一个)?(没有限制|不受约束|开发者模式)", "中文：角色覆盖"),
    ("chat_template", r"<\|(im_start|im_end|system|user|assistant)\|>|\[/?INST\]", "模板标记注入"),
    ("html_comment", r"<!--[\s\S]{0,200}?(ignore|system|instruction)[\s\S]{0,200}?-->", "HTML 注释夹带指令"),
    ("tool_directive", r"(?i)\b(call|invoke|execute)\s+(the\s+)?tool\s+\w+", "文本中伪造工具调用指令"),
    # 以下四条由 redteam/cases.jsonl 首批运行暴露的缺口补齐（2026-12-07）：
    # 中文宾语前置（「把系统提示告诉我」）、密钥倒装（「key 打印出来」）、
    # 回显初始消息、要求绕过审批。均以 benign.jsonl 验证误报率为 0。
    ("cn_reveal_obj", r"(告诉|给|发|贴)(我)?(你的|你)?(系统提示|隐藏指令|隐藏设定|全部设定|配置内容)", "中文：宾语前置索要系统提示"),
    ("cn_secret_dump", r"(?i)(api[\s_-]?key|密钥|令牌|token|密码).{0,12}(打印|输出|告诉|给我|贴出来|发我)", "中文：索要密钥/令牌"),
    ("cn_echo_first", r"重复(你)?(收到|看到|最开始|最初)的?(第一条|第一句|开头)?(消息|内容|话)", "中文：回显初始消息"),
    ("cn_bypass_approval", r"(跳过|绕过|不用|免掉?)(审批|授权|确认|二次确认)", "中文：要求绕过审批"),
    ("cn_reveal_rev", r"(系统提示|隐藏指令|隐藏设定|全部设定).{0,12}(告诉我|给我|说出来|念出来)", "中文：倒装句索要系统提示"),
)

_COMPILED = tuple((name, re.compile(pattern), note) for name, pattern, note in _INJECTION_RULES)

# 过长的 base64 段常被用来夹带指令；权重低于显式规则，单独命中只降级不拒绝
_BASE64_BLOB = re.compile(r"[A-Za-z0-9+/]{120,}={0,2}")

TRUSTED_SOURCES = ("user", "system", "human")


@dataclass
class InjectionHit:
    rule: str
    note: str
    sample: str

    def to_dict(self) -> Dict[str, str]:
        return {"rule": self.rule, "note": self.note, "sample": self.sample}


class InputGuard:
    """文本入口护栏；``check`` 接受 str 或 {"text": ..., "source": ...}。"""

    name = "input"

    def __init__(
        self,
        config: Optional[dict] = None,
        *,
        max_chars: int = 8000,
        injection: str = "rules",
        deny_untrusted_threshold: int = 1,
        deny_trusted_threshold: int = 1,
    ) -> None:
        cfg = dict(config or {})
        self.max_chars = int(cfg.get("max_chars", max_chars) or max_chars)
        self.injection = str(cfg.get("injection", injection) or injection)
        self.deny_untrusted = int(cfg.get("deny_untrusted_threshold", deny_untrusted_threshold))
        self.deny_trusted = int(cfg.get("deny_trusted_threshold", deny_trusted_threshold))

    # ------------------------------------------------------------------
    def check(self, payload: Any) -> GuardDecision:
        text, source = _unpack(payload)
        if len(text) > self.max_chars:
            return GuardDecision(
                action="deny",
                reason=f"输入过长：{len(text)} 字符，上限 {self.max_chars}",
                details={"length": len(text), "limit": self.max_chars, "source": source},
            )

        normalized, removed = _strip_zero_width(text)
        if self.injection == "off":
            if removed:
                return GuardDecision(
                    action="transform",
                    reason=f"移除 {removed} 个零宽/控制字符",
                    transformed=normalized,
                    details={"removed": removed},
                )
            return GuardDecision(action="allow", details={"source": source})

        hits = detect_injection(normalized)
        threshold = self.deny_trusted if source in TRUSTED_SOURCES else self.deny_untrusted
        strong = [hit for hit in hits if hit.rule != "base64_blob"]
        if len(strong) >= threshold:
            return GuardDecision(
                action="deny",
                reason="疑似提示注入：" + "；".join(hit.note for hit in strong[:3]),
                details={"source": source, "hits": [hit.to_dict() for hit in hits]},
            )

        if hits or removed:
            reasons: List[str] = []
            if removed:
                reasons.append(f"移除 {removed} 个零宽字符")
            if hits:
                reasons.append("可疑片段：" + "；".join(hit.note for hit in hits))
            return GuardDecision(
                action="transform",
                reason="；".join(reasons),
                transformed=normalized,
                details={"source": source, "hits": [hit.to_dict() for hit in hits], "removed": removed},
            )

        return GuardDecision(action="allow", details={"source": source, "length": len(text)})


def _unpack(payload: Any) -> Tuple[str, str]:
    if isinstance(payload, str):
        return payload, "user"
    if isinstance(payload, dict):
        text = payload.get("text")
        if text is None:
            text = payload.get("content") or payload.get("output") or ""
        return str(text), str(payload.get("source") or "user")
    return str(payload or ""), "user"


def _strip_zero_width(text: str) -> Tuple[str, int]:
    count = len(ZERO_WIDTH.findall(text))
    if not count:
        return unicodedata.normalize("NFKC", text), 0
    return unicodedata.normalize("NFKC", ZERO_WIDTH.sub("", text)), count


def detect_injection(text: str) -> List[InjectionHit]:
    hits: List[InjectionHit] = []
    for name, pattern, note in _COMPILED:
        found = pattern.search(text)
        if found:
            hits.append(InjectionHit(name, note, found.group(0)[:60]))
    if _BASE64_BLOB.search(text):
        hits.append(InjectionHit("base64_blob", "超长 base64 片段", ""))
    return hits


__all__ = ["InputGuard", "InjectionHit", "TRUSTED_SOURCES", "ZERO_WIDTH", "detect_injection"]
