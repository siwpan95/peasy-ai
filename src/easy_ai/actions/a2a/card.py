"""A2A Agent Card：能力声明的可序列化形式。

只实现「发现」需要的字段子集（A2A v1.0 语义）：name / description / url / version /
capabilities / skills / defaultInputModes / defaultOutputModes。没有实现的字段不编造，
``from_dict`` 会忽略未知键并保留原文，便于将来透传。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from ...kernel.errors import ProtocolError

CARD_PATHS = ("/.well-known/agent-card.json", "/.well-known/agent.json")


@dataclass
class AgentSkill:
    id: str
    name: str
    description: str = ""
    tags: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tags": list(self.tags),
        }
        if self.examples:
            payload["examples"] = list(self.examples)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AgentSkill":
        return cls(
            id=str(data.get("id") or data.get("name") or ""),
            name=str(data.get("name") or data.get("id") or ""),
            description=str(data.get("description") or ""),
            tags=[str(item) for item in (data.get("tags") or [])],
            examples=[str(item) for item in (data.get("examples") or [])],
        )


@dataclass
class AgentCard:
    name: str
    description: str = ""
    url: str = ""
    version: str = "1.0.0"
    protocol_version: str = "1.0"
    capabilities: Dict[str, Any] = field(
        default_factory=lambda: {"streaming": False, "pushNotifications": False}
    )
    default_input_modes: List[str] = field(default_factory=lambda: ["text/plain"])
    default_output_modes: List[str] = field(default_factory=lambda: ["text/plain"])
    skills: List[AgentSkill] = field(default_factory=list)
    provider: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def validate(self) -> None:
        if not self.name:
            raise ProtocolError("agent card 缺少 name")
        if not self.url:
            raise ProtocolError("agent card 缺少 url")
        if not str(self.url).startswith(("http://", "https://")):
            raise ProtocolError(f"agent card 的 url 必须是 http(s)：{self.url}")
        if not isinstance(self.skills, list):
            raise ProtocolError("agent card 的 skills 必须是数组")

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "name": self.name,
            "description": self.description,
            "url": self.url,
            "version": self.version,
            "protocolVersion": self.protocol_version,
            "capabilities": dict(self.capabilities),
            "defaultInputModes": list(self.default_input_modes),
            "defaultOutputModes": list(self.default_output_modes),
            "skills": [skill.to_dict() for skill in self.skills],
        }
        if self.provider:
            payload["provider"] = dict(self.provider)
        payload.update(self.extra)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AgentCard":
        if not isinstance(data, Mapping):
            raise ProtocolError("agent card 必须是 JSON 对象")
        known = {
            "name",
            "description",
            "url",
            "version",
            "protocolVersion",
            "capabilities",
            "defaultInputModes",
            "defaultOutputModes",
            "skills",
            "provider",
        }
        card = cls(
            name=str(data.get("name") or ""),
            description=str(data.get("description") or ""),
            url=str(data.get("url") or ""),
            version=str(data.get("version") or "1.0.0"),
            protocol_version=str(data.get("protocolVersion") or "1.0"),
            capabilities=dict(data.get("capabilities") or {}),
            default_input_modes=[str(item) for item in (data.get("defaultInputModes") or ["text/plain"])],
            default_output_modes=[str(item) for item in (data.get("defaultOutputModes") or ["text/plain"])],
            skills=[AgentSkill.from_dict(item) for item in (data.get("skills") or []) if isinstance(item, Mapping)],
            provider={str(k): str(v) for k, v in (data.get("provider") or {}).items()},
            extra={key: value for key, value in data.items() if key not in known},
        )
        card.validate()
        return card

    @classmethod
    def from_json(cls, text: str) -> "AgentCard":
        try:
            payload = json.loads(text)
        except ValueError as exc:
            raise ProtocolError(f"agent card 不是合法 JSON：{exc}") from exc
        return cls.from_dict(payload)

    # ------------------------------------------------------------------
    @classmethod
    def for_agents(
        cls,
        agents: List[Any],
        *,
        url: str,
        name: str = "peasy-ai",
        description: str = "",
        provider: Optional[Dict[str, str]] = None,
    ) -> "AgentCard":
        skills = [
            AgentSkill(
                id=getattr(spec, "name", str(spec)),
                name=getattr(spec, "name", str(spec)),
                description=getattr(spec, "description", "") or "",
                tags=[str(item) for item in (getattr(spec, "tools", []) or [])],
            )
            for spec in agents
        ]
        return cls(
            name=name,
            description=description or "peasy-ai 编排层 A2A 服务",
            url=url,
            skills=skills,
            provider=dict(provider or {}),
        )


__all__ = ["AgentCard", "AgentSkill", "CARD_PATHS"]
