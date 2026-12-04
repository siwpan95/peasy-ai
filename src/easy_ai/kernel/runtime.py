"""Runtime：把配置、容器、生命周期、内置 Null 组件装到一起的运行时门面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

from .config import Config
from .context import Context
from .events import EventBus
from .flags import FeatureFlags
from .lifecycle import LifecycleManager
from .version import API_VERSION, VERSION

_log = logging.getLogger(__name__)


class Runtime:
    """默认什么都不启用：所有能力注册为 Null 实现，行为与 1.x 一致。"""

    def __init__(
        self,
        config: Optional[Union[Config, str, Path]] = None,
        *,
        auto_start: bool = False,
    ) -> None:
        if isinstance(config, Config):
            self.config = config
        elif config is None:
            self.config = Config.load()
        else:
            self.config = Config.load(str(config))
        self.flags = FeatureFlags(self.config)
        self.events = EventBus()
        self.lifecycle = LifecycleManager()
        self.context = Context(self.config, self.events)
        self._started = False
        self._register_builtins()
        if auto_start:
            self.start()

    # ------------------------------------------------------------------
    # 内置 Null 组件
    # ------------------------------------------------------------------
    def _register_builtins(self) -> None:
        from easy_ai.actions import DenyTool, ToolExecutor
        from easy_ai.guardrails import AllowAllGuard, GuardChain
        from easy_ai.knowledge import NullIndex, NullRetriever
        from easy_ai.memory import MemoryManager, NullMemory
        from easy_ai.orchestration import JsonCheckpointStore, MemoryCheckpointStore
        from easy_ai.models import NullProvider
        from easy_ai.models.providers import PROVIDERS
        from easy_ai.reasoning import SingleStepPlanner
        from easy_ai.telemetry import NullExporter, Tracer, tracer_from_config

        self.context.register("models", "null", NullProvider)
        for type_name, factory in PROVIDERS.items():
            self.context.register("models", type_name, factory)
        # 配置里的默认键是 local-tiny（连字符），与类型名 local_tiny 并存
        self.context.register("models", "local-tiny", PROVIDERS["local_tiny"])
        self.context.register("memory", "null", NullMemory)
        self.context.register(
            "memory", "manager", lambda cfg=None: MemoryManager.from_config(self.config)
        )
        self.context.register("tools", "deny", DenyTool)
        self.context.register(
            "tools",
            "executor",
            lambda cfg=None: ToolExecutor.from_config(
                self.config, events=self.events, tracer=self.context.tracer
            ),
        )
        self.context.register("index", "null", NullIndex)
        self.context.register("retrievers", "null", NullRetriever)
        self.context.register("guards", "allow", AllowAllGuard)
        self.context.register(
            "guards", "chain", lambda cfg=None: GuardChain.from_config(self.config)
        )
        self.context.register("planners", "single", SingleStepPlanner)
        from easy_ai.packs import builtin_loader

        self._packs = builtin_loader(self.context)
        self._packs.load_all()
        self.context.register("checkpoints", "memory", MemoryCheckpointStore)
        self.context.register(
            "checkpoints",
            "json",
            lambda cfg=None: JsonCheckpointStore(
                {"dir": self.config.get("orchestration.checkpoint.dir", ".peasy/runs")}
            ),
        )
        self.context.register("exporters", "null", NullExporter)

        if self.context.tracer is None:
            # 默认 Null 导出器；features.telemetry=true 时才写 .peasy/traces.jsonl
            self.context.tracer = tracer_from_config(self.config)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self) -> "Runtime":
        if self._started:
            return self
        self.lifecycle.start(self.context)
        self._started = True
        self.events.emit(
            "kernel.started",
            {"version": VERSION, "api_version": API_VERSION, "profile": self.config.get("profile")},
        )
        _log.debug("Runtime 已启动：%s", VERSION)
        return self

    def stop(self) -> None:
        if not self._started:
            self.context.close()
            return
        self.events.emit("kernel.stopping", {"version": VERSION})
        self.lifecycle.stop()
        self.context.close()
        self._started = False

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "Runtime":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------
    def info(self) -> Dict[str, Any]:
        return {
            "version": VERSION,
            "api_version": API_VERSION,
            "profile": self.config.get("profile"),
            "started": self._started,
            "features": self.flags.all(),
            "capabilities": self.flags.capabilities(),
            "context": self.context.info(),
            "lifecycle": self.lifecycle.states(),
        }

    @property
    def started(self) -> bool:
        return self._started

    def __repr__(self) -> str:
        return f"<Runtime version={VERSION} started={self._started} profile={self.config.get('profile')}>"
