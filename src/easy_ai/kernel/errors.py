"""统一错误分类：一个 code、一个可重试标记、一条用户可读文案。

设计约束：
- 不依赖任何第三方库；
- 序列化结果可直接进 JSON 日志 / trace / HTTP 响应；
- 业务层只抛 ``PeasyError`` 子类，CLI 与 HTTP 只按 ``code`` 映射退出码/状态码。
"""
from __future__ import annotations

from typing import Any, Dict, Optional


class PeasyError(Exception):
    """所有框架错误的基类。"""

    code: str = "PEASY_ERROR"
    retryable: bool = False
    http_status: int = 500

    def __init__(
        self,
        message: str = "",
        *,
        details: Optional[Dict[str, Any]] = None,
        user_message: Optional[str] = None,
    ) -> None:
        text = message or self.__class__.__doc__ or self.code
        super().__init__(text)
        self.message = text
        self.details: Dict[str, Any] = dict(details or {})
        self.user_message = user_message or text
        if "retryable" in self.details:
            self.retryable = bool(self.details["retryable"])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "user_message": self.user_message,
            "retryable": self.retryable,
            "details": self.details,
        }

    def __str__(self) -> str:  # pragma: no cover - 直观输出
        if self.details:
            return f"[{self.code}] {self.message} {self.details}"
        return f"[{self.code}] {self.message}"


class ConfigError(PeasyError):
    """配置缺失、类型错误或迁移失败。"""

    code = "CONFIG_ERROR"
    http_status = 400


class ContractError(PeasyError):
    """协议/接口契约被破坏（缺方法、依赖环、重复注册）。"""

    code = "CONTRACT_ERROR"
    http_status = 500


class ProviderError(PeasyError):
    """模型 provider 调用失败。"""

    code = "PROVIDER_ERROR"
    retryable = True
    http_status = 502


class ToolError(PeasyError):
    """工具执行失败。"""

    code = "TOOL_ERROR"
    http_status = 500


class PolicyDenied(PeasyError):
    """策略拒绝执行。"""

    code = "POLICY_DENIED"
    http_status = 403


class ApprovalRequired(PeasyError):
    """需要人工审批后才能继续。"""

    code = "APPROVAL_REQUIRED"
    http_status = 409


class BudgetExceeded(PeasyError):
    """步数 / token / 成本预算超限。"""

    code = "BUDGET_EXCEEDED"
    http_status = 429


class CheckpointError(PeasyError):
    """检查点读写或恢复失败。"""

    code = "CHECKPOINT_ERROR"
    http_status = 500


class ProtocolError(PeasyError):
    """MCP / A2A / HTTP 协议层错误。"""

    code = "PROTOCOL_ERROR"
    http_status = 502


class FeatureDisabled(PeasyError):
    """能力未启用（默认关闭时的正常路径）。"""

    code = "FEATURE_DISABLED"
    http_status = 400


class NotImplementedFeature(PeasyError):
    """骨架已存在但实现尚未落地。"""

    code = "NOT_IMPLEMENTED"
    http_status = 501
