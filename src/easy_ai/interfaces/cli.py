"""CLI 骨架：doctor / config / init 可用，其余命令先注册为桩。

设计：本模块只被 ``easy_ai.main`` 调用，不在包根导入，避免拖慢 ``import easy_ai``。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys

from ..kernel.config import Config
from ..kernel.flags import FeatureFlags
from ..kernel.version import API_VERSION, VERSION, check_pyproject, distribution_version

_OPTIONAL_DEPS = ("numpy", "jieba", "sklearn", "httpx", "fastapi", "uvicorn", "opentelemetry")

# 命令 → 计划阶段（桩命令用）
_STUBS = {
    "run": "P5 编排层",
    "agent": "P5 编排层",
    "serve": "P7 接口层",
    "tool": "P4 行动层",
    "mcp": "P4 行动层",
    "eval": "P6 安全与评测",
    "trace": "P6 可观测",
    "plugin": "P9 生态",
    "quality": "P8 领域包",
}


def _add_config_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="配置文件路径（默认：内置默认值）")


def _add_stub(subparsers, name: str) -> None:
    phase = _STUBS[name]
    parser = subparsers.add_parser(name, help=f"{phase}（当前为骨架）")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="透传参数")
    parser.set_defaults(_peasy_handler="stub", _peasy_phase=phase, _peasy_name=name)


def add_subparsers(subparsers) -> None:
    """把框架命令注册到 ``easy_ai.main`` 的 subparsers。"""
    # doctor
    p_doctor = subparsers.add_parser("doctor", help="环境诊断（版本/依赖/配置/能力）")
    _add_config_option(p_doctor)
    p_doctor.add_argument("--json", action="store_true", help="输出 JSON")
    p_doctor.set_defaults(_peasy_handler="doctor")

    # init
    p_init = subparsers.add_parser("init", help="生成 peasy.config.json")
    p_init.add_argument("--path", default="peasy.config.json", help="输出路径")
    p_init.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    p_init.set_defaults(_peasy_handler="init")

    # config
    p_config = subparsers.add_parser("config", help="配置查看 / 校验 / 解释 / 迁移")
    config_sub = p_config.add_subparsers(dest="config_cmd")
    for name, help_text in (
        ("show", "打印合并后的完整配置"),
        ("validate", "校验配置并报告错误"),
        ("explain", "解释某个配置项的来源"),
        ("migrate", "把 v1 配置迁移为 v2"),
    ):
        child = config_sub.add_parser(name, help=help_text)
        _add_config_option(child)
        if name == "explain":
            child.add_argument("path", help="点号路径，如 models.default")
        if name == "migrate":
            child.add_argument("--out", default="peasy.config.json", help="输出路径")
    p_config.set_defaults(_peasy_handler="config")

    # model
    p_model = subparsers.add_parser("model", help="模型层：列表 / 探测 / 对话")
    model_sub = p_model.add_subparsers(dest="model_cmd")
    for name, help_text in (
        ("list", "列出配置的 provider 与能力"),
        ("probe", "探测 provider 可用性"),
        ("chat", "向指定 provider 发一条消息"),
    ):
        child = model_sub.add_parser(name, help=help_text)
        _add_config_option(child)
        if name == "list":
            child.add_argument("--json", action="store_true", help="输出 JSON")
        if name == "probe":
            child.add_argument("name", nargs="?", default=None, help="provider 名称（默认全部已启用）")
            child.add_argument("--live", action="store_true", help="实际发一条短消息")
        if name == "chat":
            child.add_argument("--provider", default=None, help="provider 名称（默认按路由策略）")
            child.add_argument("--message", default="你好", help="用户消息")
            child.add_argument("--stream", action="store_true", help="流式输出")
            child.add_argument("--strategy", default=None, help="路由策略")
            child.add_argument("--max-tokens", type=int, default=None, help="最大生成 token")
    p_model.set_defaults(_peasy_handler="model")

    # memory
    p_memory = subparsers.add_parser("memory", help="记忆层：列表 / 检索 / 巩固 / 导出 / 删除 / 迁移")
    memory_sub = p_memory.add_subparsers(dest="memory_cmd")
    for name, help_text in (
        ("list", "列出记忆条目"),
        ("search", "按关键词检索"),
        ("stats", "统计各类记忆数量"),
        ("consolidate", "去重与置信度衰减"),
        ("export", "导出为 JSON"),
        ("forget", "按条件删除（需 --yes）"),
        ("import-legacy", "迁移 1.x MemoryStore JSON"),
    ):
        child = memory_sub.add_parser(name, help=help_text)
        _add_config_option(child)
        if name in ("list", "search"):
            child.add_argument("--kind", default=None, help="episodic / semantic / procedural / profile")
            child.add_argument("--scope", default=None, help="命名空间")
            child.add_argument("--limit", type=int, default=20, help="返回条数")
            child.add_argument("--json", action="store_true", help="输出 JSON")
        if name == "search":
            child.add_argument("query", help="关键词")
        if name == "stats":
            child.add_argument("--json", action="store_true", help="输出 JSON")
        if name == "consolidate":
            child.add_argument("--scope", default=None, help="限定命名空间")
        if name == "export":
            child.add_argument("--scope", default=None, help="限定命名空间")
            child.add_argument("--out", default=None, help="输出文件（默认打印）")
        if name == "forget":
            child.add_argument("--id", action="append", default=[], help="按 id 删除，可重复")
            child.add_argument("--kind", default=None, help="按类型删除")
            child.add_argument("--scope", default=None, help="按命名空间删除")
            child.add_argument("--before", default=None, help="删除该时间之前的条目")
            child.add_argument("--text", default=None, help="按关键词删除")
            child.add_argument("--yes", action="store_true", help="确认执行删除")
        if name == "import-legacy":
            child.add_argument("path", help="旧 memory.json 路径")
    p_memory.set_defaults(_peasy_handler="memory")

    # index
    p_index = subparsers.add_parser("index", help="知识索引：构建 / 检索 / 统计 / 删除")
    index_sub = p_index.add_subparsers(dest="index_cmd")
    for name, help_text in (
        ("build", "构建或增量更新索引"),
        ("search", "检索片段"),
        ("context", "检索并组装引用上下文"),
        ("stats", "索引统计"),
        ("drop", "清空索引（需 --yes）"),
    ):
        child = index_sub.add_parser(name, help=help_text)
        _add_config_option(child)
        if name == "build":
            child.add_argument("--path", action="append", default=[], help="文件或目录，可重复")
            child.add_argument("--force", action="store_true", help="忽略哈希，全部重建")
            child.add_argument("--json", action="store_true", help="输出 JSON")
        if name in ("search", "context"):
            child.add_argument("query", help="查询文本")
            child.add_argument("--top-k", type=int, default=8, help="返回条数")
            child.add_argument("--json", action="store_true", help="输出 JSON")
        if name == "search":
            child.add_argument("--mode", default=None, help="bm25 / vector / hybrid")
        if name == "context":
            child.add_argument("--max-chars", type=int, default=4000, help="上下文最大字符数")
        if name == "stats":
            child.add_argument("--json", action="store_true", help="输出 JSON")
        if name == "drop":
            child.add_argument("--yes", action="store_true", help="确认删除")
    p_index.set_defaults(_peasy_handler="index")

    # 桩命令
    for name in _STUBS:
        _add_stub(subparsers, name)


# ----------------------------------------------------------------------
# 处理函数
# ----------------------------------------------------------------------
def _cmd_doctor(args: argparse.Namespace) -> bool:
    config = Config.load(args.config)
    flags = FeatureFlags(config)
    validation = config.validate()
    ok, version_message = check_pyproject()
    capabilities = flags.capabilities()
    optional = {name: importlib.util.find_spec(name) is not None for name in _OPTIONAL_DEPS}

    report = {
        "version": VERSION,
        "api_version": API_VERSION,
        "distribution": distribution_version(),
        "python": platform.python_version(),
        "platform": sys.platform,
        "config": config.path or "(defaults)",
        "config_sources": len(config.sources),
        "config_ok": validation.ok,
        "config_errors": validation.errors,
        "config_warnings": validation.warnings,
        "version_check": version_message,
        "version_ok": ok,
        "features": flags.all(),
        "capabilities": capabilities,
        "optional_dependencies": optional,
    }

    if getattr(args, "json", False):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return True

    print("peasy-ai doctor")
    print(f"  版本        {VERSION}（API {API_VERSION}，分发 {report['distribution'] or '源码'}）")
    print(f"  Python      {report['python']} / {report['platform']}")
    print(f"  配置        {report['config']}")
    print(f"  版本核对    {'OK' if ok else 'FAIL'}：{version_message}")
    print(f"  配置校验    {'OK' if validation.ok else f'{len(validation.errors)} 个错误'}")
    for error in validation.errors:
        print(f"    - {error}")
    for warning in validation.warnings:
        print(f"    ! {warning}")
    print("  可选依赖    " + "  ".join(f"{name}={'yes' if present else 'no'}" for name, present in optional.items()))
    print("  能力")
    for name, info in capabilities.items():
        state = "on " if info["enabled"] else "off"
        missing = f"  缺 {','.join(info['missing'])}" if info["missing"] else ""
        print(f"    {name:18} {state}{missing}")
    return True


def _cmd_init(args: argparse.Namespace) -> bool:
    from pathlib import Path

    target = Path(args.path).expanduser()
    if target.exists() and not args.force:
        print(f"文件已存在：{target}（加 --force 覆盖）")
        raise SystemExit(1)
    Config.load().save(str(target))
    print(f"已生成：{target}")
    return True


def _cmd_config(args: argparse.Namespace) -> bool:
    if not getattr(args, "config_cmd", None):
        print("用法：peasy-ai config {show|validate|explain|migrate}")
        raise SystemExit(2)

    config = Config.load(args.config)

    if args.config_cmd == "show":
        print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
        return True

    if args.config_cmd == "validate":
        result = config.validate()
        for error in result.errors:
            print(f"ERROR  {error}")
        for warning in result.warnings:
            print(f"WARN   {warning}")
        print(f"结果：{len(result.errors)} 错误 / {len(result.warnings)} 警告")
        if result.errors:
            raise SystemExit(1)
        return True

    if args.config_cmd == "explain":
        info = config.explain(args.path)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return True

    if args.config_cmd == "migrate":
        config.save(args.out)
        print(f"已写入 v{config.get('schema_version')}：{args.out}")
        return True

    return False


def _cmd_index(args: argparse.Namespace) -> bool:
    from ..knowledge import IndexManager, KnowledgeBase

    if not getattr(args, "index_cmd", None):
        print("用法：peasy-ai index {build|search|context|stats|drop}")
        raise SystemExit(2)

    config = Config.load(args.config)

    if args.index_cmd == "build":
        manager = IndexManager(config)
        try:
            result = manager.build(args.path or None, force=args.force)
        finally:
            manager.close()
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(
                f"文档 {result['documents']}（新增 {result['added_docs']} / 跳过 "
                f"{result['skipped_docs']} / 移除 {result['removed_docs']}），"
                f"chunk {result['chunks']}，后端 {result['backend']}"
            )
        return True

    if args.index_cmd == "search":
        manager = IndexManager(config)
        try:
            hits = manager.search(args.query, top_k=args.top_k, mode=args.mode)
        finally:
            manager.close()
        if args.json:
            print(json.dumps([hit.to_dict() for hit in hits], ensure_ascii=False, indent=2))
        else:
            for hit in hits:
                text = (hit.metadata.get("raw_text") or hit.text).replace("\n", " ")[:60]
                print(f"{hit.score:.6f}  {hit.doc_id}:{hit.chunk_id}  {text}")
        return True

    if args.index_cmd == "context":
        kb = KnowledgeBase(config)
        try:
            payload = kb.context(args.query, top_k=args.top_k, max_chars=args.max_chars)
        finally:
            kb.close()
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(payload["context"])
            print("\n引用：")
            for citation in payload["citations"]:
                print(f"  [{citation['n']}] {citation.get('source', citation['doc_id'])}")
        return True

    if args.index_cmd == "stats":
        manager = IndexManager(config)
        try:
            payload = manager.stats()
        finally:
            manager.close()
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"后端 {payload['backend']}  chunk {payload['count']}  文档 {payload.get('docs', 0)}")
            print(f"路径 {payload['path']}  模式 {payload['mode']}")
            manifest = payload.get("manifest") or {}
            if manifest.get("source_hash"):
                print(f"来源哈希 {manifest['source_hash']}  构建于 {manifest.get('created_at')}")
        return True

    if args.index_cmd == "drop":
        if not args.yes:
            print("清空索引不可逆；确认后加 --yes 重跑")
            raise SystemExit(2)
        manager = IndexManager(config)
        try:
            count = manager.drop()
        finally:
            manager.close()
        print(f"已清空 {count} 个 chunk")
        return True

    return False


def _cmd_memory(args: argparse.Namespace) -> bool:
    from ..memory import MemoryManager

    if not getattr(args, "memory_cmd", None):
        print("用法：peasy-ai memory {list|search|stats|consolidate|export|forget|import-legacy}")
        raise SystemExit(2)

    config = Config.load(args.config)
    manager = MemoryManager.from_config(config)

    def emit(items, as_json: bool) -> None:
        if as_json:
            print(json.dumps([item.to_dict() for item in items], ensure_ascii=False, indent=2))
            return
        for item in items:
            text = item.text.replace("\n", " ")[:60]
            print(f"{item.id:12} {item.kind:10} {item.scope:10} {item.confidence:.2f}  {text}")

    if args.memory_cmd == "list":
        emit(manager.store.all(kind=args.kind, scope=args.scope)[: args.limit], args.json)
        return True

    if args.memory_cmd == "search":
        items = manager.search(args.query, kind=args.kind, scope=args.scope, limit=args.limit)
        emit(items, args.json)
        return True

    if args.memory_cmd == "stats":
        payload = manager.stats()
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"后端 {payload['backend']}  总数 {payload['count']}")
            print("类型 " + ", ".join(f"{key}={value}" for key, value in payload["kinds"].items()))
            print("范围 " + ", ".join(f"{key}={value}" for key, value in payload["scopes"].items()))
        return True

    if args.memory_cmd == "consolidate":
        print(json.dumps(manager.consolidate(args.scope), ensure_ascii=False, indent=2))
        return True

    if args.memory_cmd == "export":
        payload = manager.export(args.scope)
        if args.out:
            from pathlib import Path

            target = Path(args.out).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"已导出 {payload['count']} 条：{target}")
        else:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return True

    if args.memory_cmd == "forget":
        selector = {}
        if args.id:
            selector["ids"] = args.id
        if args.kind:
            selector["kind"] = args.kind
        if args.scope:
            selector["scope"] = args.scope
        if args.before:
            selector["before"] = args.before
        if args.text:
            selector["text"] = args.text
        if not selector:
            print("至少给一个条件：--id / --kind / --scope / --before / --text")
            raise SystemExit(2)
        if not args.yes:
            print("删除不可逆；确认后加 --yes 重跑")
            raise SystemExit(2)
        print(f"已删除 {manager.forget(selector)} 条")
        return True

    if args.memory_cmd == "import-legacy":
        print(json.dumps(manager.import_legacy(args.path), ensure_ascii=False))
        return True

    return False


def _cmd_model(args: argparse.Namespace) -> bool:
    from ..models import ChatRequest, Message, ModelRouter

    if not getattr(args, "model_cmd", None):
        print("用法：peasy-ai model {list|probe|chat}")
        raise SystemExit(2)

    config = Config.load(args.config)
    router = ModelRouter(config)

    if args.model_cmd == "list":
        rows = router.describe()
        if getattr(args, "json", False):
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return True
        print(f"默认 {router.default or '(未设置)'}  策略 {router.strategy}")
        print(f"{'名称':14} {'类型':16} {'启用':4} {'可用':4} {'模型':16} 能力")
        for row in rows:
            caps = row["capabilities"]
            flags = ",".join(
                name for name in ("tools", "streaming", "json_schema", "embeddings", "rerank")
                if caps.get(name)
            )
            print(
                f"{row['name']:14} {row['type']:16} "
                f"{'yes' if row['enabled'] else 'no':4} "
                f"{'yes' if row['available'] else 'no':4} "
                f"{row['model'][:16]:16} {flags}"
            )
        return True

    if args.model_cmd == "probe":
        names = [args.name] if args.name else [row["name"] for row in router.describe() if row["enabled"]]
        if not names:
            print("没有已启用的 provider")
            return True
        failures = 0
        for name in names:
            target = router.providers.get(name)
            if target is None:
                print(f"{name}: 未配置")
                failures += 1
                continue
            available = target.provider.available()
            line = f"{name}: {'可用' if available else '不可用'}（{target.type}）"
            if available and getattr(args, "live", False):
                try:
                    response = target.provider.chat(
                        ChatRequest(messages=[Message(role="user", content="ping")], max_tokens=8)
                    )
                    line += f" live=ok reply={response.message.content[:30]!r}"
                except Exception as exc:
                    line += f" live=fail {exc}"
                    failures += 1
            print(line)
            if not available:
                failures += 1
        if failures:
            raise SystemExit(1)
        return True

    if args.model_cmd == "chat":
        request = ChatRequest(
            messages=[Message(role="user", content=args.message)],
            max_tokens=args.max_tokens,
            stream=args.stream,
        )
        if args.provider:
            target = router.providers.get(args.provider)
            if target is None:
                print(f"未配置 provider：{args.provider}")
                raise SystemExit(1)
            if args.stream:
                for delta in target.provider.stream(request):
                    if delta.content:
                        print(delta.content, end="", flush=True)
                print()
            else:
                response = target.provider.chat(request)
                print(response.message.content)
                print(
                    f"[{args.provider} tokens={response.usage.total_tokens}]",
                    file=sys.stderr,
                )
            return True
        if args.stream:
            for delta in router.stream(request, args.strategy):
                if delta.content:
                    print(delta.content, end="", flush=True)
            print()
        else:
            response = router.chat(request, args.strategy)
            print(response.message.content)
            print(
                f"[{response.model} tokens={response.usage.total_tokens}]",
                file=sys.stderr,
            )
        return True

    return False


def dispatch(args: argparse.Namespace) -> bool:
    """处理框架命令；返回 True 表示已处理。"""
    handler = getattr(args, "_peasy_handler", None)
    if not handler:
        return False
    if handler == "doctor":
        return _cmd_doctor(args)
    if handler == "init":
        return _cmd_init(args)
    if handler == "config":
        return _cmd_config(args)
    if handler == "memory":
        return _cmd_memory(args)
    if handler == "index":
        return _cmd_index(args)
    if handler == "model":
        return _cmd_model(args)
    if handler == "stub":
        print(
            f"[{args._peasy_phase}] 命令 {args._peasy_name} 的骨架已注册，"
            f"实现尚未落地（P0）。"
        )
        raise SystemExit(2)
    return False
