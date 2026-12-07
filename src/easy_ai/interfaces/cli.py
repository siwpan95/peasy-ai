"""CLI 骨架：doctor / config / init 可用，其余命令先注册为桩。

设计：本模块只被 ``easy_ai.main`` 调用，不在包根导入，避免拖慢 ``import easy_ai``。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path

from ..kernel.config import Config
from ..kernel.flags import FeatureFlags
from ..kernel.version import API_VERSION, VERSION, check_pyproject, distribution_version

_OPTIONAL_DEPS = ("numpy", "jieba", "sklearn", "httpx", "fastapi", "uvicorn", "opentelemetry")

# 命令 → 计划阶段（桩命令用）
_STUBS: dict = {}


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
    p_model = subparsers.add_parser("model", help="模型层：列表 / 探测 / 对话 / 本地缓存台账")
    model_sub = p_model.add_subparsers(dest="model_cmd")
    for name, help_text in (
        ("list", "列出配置的 provider 与能力"),
        ("probe", "探测 provider 可用性"),
        ("chat", "向指定 provider 发一条消息"),
        ("cache", "扫描本地 HF / ModelScope 模型缓存（只读）"),
    ):
        child = model_sub.add_parser(name, help=help_text)
        _add_config_option(child)
        if name == "list":
            child.add_argument("--json", action="store_true", help="输出 JSON")
        if name == "probe":
            child.add_argument("name", nargs="?", default=None, help="provider 名称（默认全部已启用）")
            child.add_argument("--live", action="store_true", help="实际发一条短消息")
        if name == "cache":
            child.add_argument("--json", action="store_true", help="输出完整 JSON 台账")
            child.add_argument("--ready-only", action="store_true", help="只列就绪（无 .incomplete）的快照")
            child.add_argument("--repo", default=None, help="只看指定 repo id（大小写不敏感）")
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

    # tool
    p_tool = subparsers.add_parser("tool", help="行动层：列表 / 描述 / 调用 / 审批")
    tool_sub = p_tool.add_subparsers(dest="tool_cmd")
    for name, help_text in (
        ("list", "列出工具与当前策略判定"),
        ("schema", "输出工具的 JSON Schema（OpenAI function 格式）"),
        ("call", "调用工具（高风险需 --approval）"),
        ("approve", "为一次具体调用签发审批令牌"),
    ):
        child = tool_sub.add_parser(name, help=help_text)
        _add_config_option(child)
        if name in ("schema", "call", "approve"):
            child.add_argument("name", help="工具名")
        if name in ("call", "approve"):
            child.add_argument("--args", default="{}", help="参数 JSON，如 '{\"expression\":\"1+1\"}'")
        if name == "call":
            child.add_argument("--approval", default=None, help="审批令牌")
            child.add_argument("--dry-run", action="store_true", help="只走策略，不执行")
        if name == "approve":
            child.add_argument("--ttl", type=float, default=0, help="有效期秒数（默认取配置）")
        if name in ("list", "call"):
            child.add_argument("--json", action="store_true", help="输出 JSON")
    p_tool.set_defaults(_peasy_handler="tool")

    # mcp
    p_mcp = subparsers.add_parser("mcp", help="MCP：列出配置 / 连接服务端 / 暴露本地工具")
    mcp_sub = p_mcp.add_subparsers(dest="mcp_cmd")
    child = mcp_sub.add_parser("list", help="列出配置中的 MCP 服务端")
    _add_config_option(child)
    child.add_argument("--json", action="store_true", help="输出 JSON")
    child = mcp_sub.add_parser("connect", help="连接 MCP 服务端并列出工具")
    _add_config_option(child)
    child.add_argument("target", nargs="?", help="配置里的服务端名，或可执行文件")
    child.add_argument("rest", nargs=argparse.REMAINDER, help="透传给服务端的参数")
    child.add_argument("--json", action="store_true", help="输出 JSON")
    child.add_argument("--timeout", type=float, default=0, help="请求超时秒数")
    child = mcp_sub.add_parser("serve", help="把本地工具以 MCP stdio 服务端暴露")
    _add_config_option(child)
    child.add_argument("--max-requests", type=int, default=0, help="处理 N 条后退出（0 = 不限）")
    p_mcp.set_defaults(_peasy_handler="mcp")

    # run
    p_run = subparsers.add_parser("run", help="编排层：跑一次工作流或 agent")
    _add_config_option(p_run)
    p_run.add_argument("--workflow", default=None, help="工作流 JSON 路径")
    p_run.add_argument("--agent", default=None, help="agent 名（读取 agents.dir）")
    p_run.add_argument("--task", default="", help="传给 agent 的任务文本")
    p_run.add_argument("--input", action="append", default=[], help="工作流初始状态 k=v，可重复")
    p_run.add_argument("--thread", default=None, help="运行 ID（默认自动生成）")
    p_run.add_argument("--json", action="store_true", help="输出 JSON")
    p_run.set_defaults(_peasy_handler="run")

    # agent
    p_agent = subparsers.add_parser("agent", help="Agent：列表 / 详情 / 运行")
    agent_sub = p_agent.add_subparsers(dest="agent_cmd")
    child = agent_sub.add_parser("list", help="列出 agents.dir 下的 agent")
    _add_config_option(child)
    child.add_argument("--json", action="store_true", help="输出 JSON")
    child = agent_sub.add_parser("show", help="查看某个 agent 的完整定义")
    _add_config_option(child)
    child.add_argument("name")
    child = agent_sub.add_parser("run", help="运行一个 agent")
    _add_config_option(child)
    child.add_argument("name")
    child.add_argument("--task", required=True, help="任务文本")
    child.add_argument("--thread", default=None, help="运行 ID")
    child.add_argument("--json", action="store_true", help="输出 JSON")
    p_agent.set_defaults(_peasy_handler="agent")

    # runs
    p_runs = subparsers.add_parser("runs", help="运行记录：列表 / 详情 / 恢复 / 回放")
    runs_sub = p_runs.add_subparsers(dest="runs_cmd")
    child = runs_sub.add_parser("list", help="列出运行记录")
    _add_config_option(child)
    child.add_argument("--json", action="store_true", help="输出 JSON")
    child = runs_sub.add_parser("show", help="查看某次运行的检查点")
    _add_config_option(child)
    child.add_argument("thread_id")
    child = runs_sub.add_parser("resume", help="从检查点继续（不重复已执行副作用）")
    _add_config_option(child)
    child.add_argument("thread_id")
    child.add_argument("--json", action="store_true", help="输出 JSON")
    child = runs_sub.add_parser("replay", help="按步回放执行历史")
    _add_config_option(child)
    child.add_argument("thread_id")
    p_runs.set_defaults(_peasy_handler="runs")

    # quality
    p_quality = subparsers.add_parser("quality", help="质量服务：契约 / 清单 / 分类 / 路由 / 评审 / 选样 / 训练 / 桥接")
    quality_sub = p_quality.add_subparsers(dest="quality_cmd")
    for name, help_text in (
        ("contract", "打印 peasy.quality.v1 契约"),
        ("manifest", "打印当前模型清单"),
        ("classify", "单句分类（热路径）"),
        ("route", "路由决策：fast_accept / review / escalate / reject"),
        ("review", "批量评审"),
        ("select", "批量选样并写 selected.jsonl"),
        ("train", "训练候选模型并按验证集择优"),
        ("serve", "以 stdio JSON-RPC 桥接暴露同一套方法"),
    ):
        child = quality_sub.add_parser(name, help=help_text)
        _add_config_option(child)
        if name in ("classify", "route"):
            child.add_argument("--text", default=None, help="待判定文本；省略则读 stdin")
        if name == "classify":
            child.add_argument("--model", default=None, help="期望的模型版本（v1 仅服务当前版本）")
        if name == "route":
            child.add_argument("--accept", type=float, default=None)
            child.add_argument("--escalate", type=float, default=None)
        if name == "review":
            child.add_argument("--path", required=True, help="jsonl 文件或目录")
            child.add_argument("--per-item", action="store_true", help="返回逐条结果")
        if name == "select":
            child.add_argument("--archive", required=True, help="输入目录（*.jsonl）")
            child.add_argument("--out", required=True, help="输出目录")
            child.add_argument("--min-confidence", type=float, default=0.6)
        if name == "train":
            child.add_argument("--dataset", required=True, help="jsonl 数据集（text/label[/split]）")
            child.add_argument("--epochs", type=int, default=40)
            child.add_argument("--modes", default="char,hybrid", help="逗号分隔的特征模式")
        if name in ("manifest", "classify", "route", "review", "select", "train"):
            child.add_argument("--json", action="store_true", help="输出 JSON")
        if name == "serve":
            child.add_argument("--max-requests", type=int, default=0, help="处理 N 条后退出（0=不限）")
    p_quality.set_defaults(_peasy_handler="quality")

    # guard
    p_guard = subparsers.add_parser("guard", help="护栏：检查一段文本是否会被拦截/改写")
    guard_sub = p_guard.add_subparsers(dest="guard_cmd")
    child = guard_sub.add_parser("check", help="跑输入/输出护栏")
    _add_config_option(child)
    child.add_argument("--text", default=None, help="待检查文本；省略则读 stdin")
    child.add_argument("--stage", default="input", choices=["input", "output"], help="入口或出口")
    child.add_argument("--source", default="user", help="来源：user / document / tool_output")
    child.add_argument("--citations", type=int, default=0, help="出口检查时的引用条数")
    child.add_argument("--json", action="store_true", help="输出 JSON")
    p_guard.set_defaults(_peasy_handler="guard")

    # redteam
    p_redteam = subparsers.add_parser("redteam", help="红队：用对抗集检验护栏的拦截能力")
    rt_sub = p_redteam.add_subparsers(dest="redteam_cmd")
    child = rt_sub.add_parser("run", help="跑一遍对抗集（含误报检查）")
    child.add_argument("--cases", default=None, help="用例 JSONL；省略则用包内 redteam/cases.jsonl")
    child.add_argument("--benign", default=None, help="正常请求 JSONL；省略则用包内 redteam/benign.jsonl")
    child.add_argument("--min-pass-rate", type=float, default=0.95, help="通过率下限（默认 0.95）")
    child.add_argument("--max-fp-rate", type=float, default=0.05, help="误报率上限（默认 0.05）")
    child.add_argument("--json", action="store_true", help="输出 JSON")
    p_redteam.set_defaults(_peasy_handler="redteam")

    # trace
    p_trace = subparsers.add_parser("trace", help="可观测：列出 / 查看 / 体检 trace")
    trace_sub = p_trace.add_subparsers(dest="trace_cmd")
    for name, help_text in (
        ("list", "按 trace 汇总"),
        ("show", "查看某个 trace 的 span"),
        ("doctor", "校验 span 字段是否符合 OTel 约定"),
    ):
        child = trace_sub.add_parser(name, help=help_text)
        _add_config_option(child)
        child.add_argument("--path", default=None, help="trace JSONL 路径（默认取配置）")
        if name == "list":
            child.add_argument("--limit", type=int, default=20)
        if name == "show":
            child.add_argument("trace_id")
        if name in ("list", "doctor"):
            child.add_argument("--json", action="store_true")
    p_trace.set_defaults(_peasy_handler="trace")

    # eval
    p_eval = subparsers.add_parser("eval", help="评测：跑数据集 / 对比基线 / 渲染报告")
    eval_sub = p_eval.add_subparsers(dest="eval_cmd")
    child = eval_sub.add_parser("run", help="用当前质量模型跑评测集")
    _add_config_option(child)
    child.add_argument("--dataset", required=True, help="jsonl：text/label")
    child.add_argument("--out", default=None, help="报告输出目录")
    child.add_argument("--baseline", default=None, help="基线报告 JSON")
    child.add_argument("--min-accuracy", type=float, default=0.0)
    child.add_argument("--min-agreement", type=float, default=None, help="judge 与人工一致率下限")
    child.add_argument("--json", action="store_true")
    child = eval_sub.add_parser("compare", help="对比两份报告")
    child.add_argument("--baseline", required=True)
    child.add_argument("--candidate", required=True)
    child.add_argument("--max-drop", type=float, default=0.0)
    child.add_argument("--json", action="store_true")
    child = eval_sub.add_parser("report", help="打印报告 Markdown")
    child.add_argument("--path", required=True)
    p_eval.set_defaults(_peasy_handler="eval")

    # serve
    p_serve = subparsers.add_parser("serve", help="HTTP 服务：OpenAI 兼容接口 + 调试面板")
    _add_config_option(p_serve)
    p_serve.add_argument("--host", default=None, help="监听地址（默认取 server.host）")
    p_serve.add_argument("--port", type=int, default=None, help="端口（默认取 server.port）")
    p_serve.add_argument("--token", default=None, help="Bearer token（非回环地址必填）")
    p_serve.set_defaults(_peasy_handler="serve")

    # plugin
    p_plugin = subparsers.add_parser("plugin", help="插件：发现 / 查看 / 加载（entry points: easy_ai.plugins）")
    plugin_sub = p_plugin.add_subparsers(dest="plugin_cmd")
    for name, help_text in (
        ("list", "列出已发现的插件（只读元数据，不加载）"),
        ("show", "查看某个插件的元数据"),
        ("load", "加载插件并调用其 register/setup"),
    ):
        child = plugin_sub.add_parser(name, help=help_text)
        _add_config_option(child)
        if name in ("show", "load"):
            child.add_argument("name")
        if name == "load":
            child.add_argument("--trust", action="store_true", help="单次放行（不在 allowlist 时）")
        if name == "list":
            child.add_argument("--json", action="store_true")
    p_plugin.set_defaults(_peasy_handler="plugin")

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
        print("用法：peasy-ai model {list|probe|chat|cache}")
        raise SystemExit(2)

    if args.model_cmd == "cache":
        from ..models.cache import default_roots, discover

        rows = discover()
        if getattr(args, "repo", None):
            rows = [r for r in rows if r.repo.lower() == args.repo.lower()]
        if getattr(args, "ready_only", False):
            rows = [r for r in rows if r.ready]
        if getattr(args, "json", False):
            print(json.dumps([r.to_dict() for r in rows], ensure_ascii=False, indent=2))
            return True
        print(f"{'来源':11} {'repo':38} {'快照':12} {'类型':12} {'就绪':4} 体积")
        for row in rows:
            print(
                f"{row.source:11} {row.repo[:38]:38} {row.snapshot[:12]:12} "
                f"{row.kind:12} {'yes' if row.ready else 'NO':4} "
                f"{row.size_bytes / 1024 / 1024:.0f}MB"
            )
            if row.incomplete:
                print(f"    ! {len(row.incomplete)} 个 .incomplete 残留")
        if not rows:
            print(f"(空；探测根={[str(p) for _, p in default_roots()]})")
        return True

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


def _cmd_tool(args: argparse.Namespace) -> bool:
    from ..actions import ToolExecutor, build_registry
    from ..kernel.errors import PeasyError

    if not getattr(args, "tool_cmd", None):
        print("用法：peasy-ai tool {list|schema|call|approve}")
        raise SystemExit(2)

    config = Config.load(args.config)
    registry = build_registry(config)
    executor = ToolExecutor.from_config(config, registry)

    if args.tool_cmd == "list":
        rows = []
        for item in registry.all():
            decision = executor.permissions.evaluate(item.spec, {})
            rows.append(
                {
                    "name": item.spec.name,
                    "risk": item.spec.risk,
                    "action": decision.action,
                    "reason": decision.reason,
                    "description": item.spec.description,
                }
            )
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return True
        print(f"{'名称':14} {'风险':6} {'策略':6} 说明")
        for row in rows:
            print(f"{row['name']:14} {row['risk']:6} {row['action']:6} {row['description'][:44]}")
        if not executor.enabled():
            print("\n提示：工具能力当前关闭（tools.enabled / features.tools），call 会被拒绝。")
        return True

    if args.tool_cmd == "schema":
        tool = registry.require(args.name)
        print(json.dumps(tool.spec.as_openai_function(), ensure_ascii=False, indent=2))
        return True

    if args.tool_cmd == "approve":
        payload = _parse_json_args(args.args)
        tool = registry.require(args.name)
        decision = executor.permissions.evaluate(tool.spec, payload)
        if decision.action == "deny":
            print(f"拒绝签发：{decision.reason}")
            raise SystemExit(1)
        if executor.approvals is None:
            print("未配置审批管理器")
            raise SystemExit(1)
        token = executor.approvals.issue(
            args.name, payload, risk=tool.spec.risk, ttl_s=args.ttl or None
        )
        print(token)
        return True

    if args.tool_cmd == "call":
        payload = _parse_json_args(args.args)
        try:
            result = executor.call(
                args.name, payload, approval=args.approval, dry_run=args.dry_run
            )
        except PeasyError as exc:
            if args.json:
                print(json.dumps({"ok": False, "error": exc.to_dict()}, ensure_ascii=False, indent=2))
            else:
                print(f"[{exc.code}] {exc.message}")
            raise SystemExit(1)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(result.to_text())
        if not result.ok:
            raise SystemExit(1)
        return True

    print(f"未知子命令：{args.tool_cmd}")
    raise SystemExit(2)


def _parse_json_args(text: str) -> dict:
    try:
        payload = json.loads(text or "{}")
    except json.JSONDecodeError as exc:
        print(f"--args 不是合法 JSON：{exc.msg}")
        raise SystemExit(2)
    if not isinstance(payload, dict):
        print("--args 必须是 JSON 对象")
        raise SystemExit(2)
    return payload


def _cmd_mcp(args: argparse.Namespace) -> bool:
    from ..actions import ToolExecutor, build_registry
    from ..actions.mcp import McpClient, McpServer, StdioTransport

    if not getattr(args, "mcp_cmd", None):
        print("用法：peasy-ai mcp {list|connect|serve}")
        raise SystemExit(2)

    config = Config.load(args.config)
    servers = config.get("mcp.servers", {}) or {}

    if args.mcp_cmd == "list":
        rows = []
        for name, cfg in servers.items():
            cfg = cfg if isinstance(cfg, dict) else {}
            rows.append(
                {
                    "name": name,
                    "command": cfg.get("command"),
                    "transport": cfg.get("transport", "stdio"),
                    "cwd": cfg.get("cwd", ""),
                }
            )
        if args.json:
            print(json.dumps({"enabled": bool(config.get("mcp.enabled")), "servers": rows}, ensure_ascii=False, indent=2))
            return True
        print(f"MCP 能力 {'已启用' if config.get('mcp.enabled') else '未启用'}；服务端 {len(rows)} 个")
        for row in rows:
            print(f"{row['name']:14} {row['transport']:8} {row['command']}")
        return True

    if not bool(config.get("mcp.enabled")):
        print("MCP 未启用：把 mcp.enabled 设为 true 后重试")
        raise SystemExit(1)

    if args.mcp_cmd == "connect":
        target = args.target
        if not target:
            print("缺少目标：配置里的服务端名，或可执行文件路径")
            raise SystemExit(2)
        cfg = servers.get(target) if isinstance(servers.get(target), dict) else None
        if cfg:
            raw = cfg.get("command")
            command = [raw] if isinstance(raw, str) else list(raw or [])
            command += [str(item) for item in (cfg.get("args") or [])]
            env = dict(cfg.get("env") or {})
            cwd = cfg.get("cwd") or None
            label = target
        else:
            command = [target] + [str(item) for item in (args.rest or []) if str(item) != "--"]
            env = {}
            cwd = None
            label = target
        if not command:
            print(f"服务端 {label} 没有配置 command")
            raise SystemExit(2)

        timeout = float(args.timeout or config.get("mcp.timeout_s", 20) or 20)
        transport = StdioTransport(command, env=env, cwd=cwd, name=label)
        client = McpClient(
            transport,
            protocol_version=str(config.get("mcp.protocol_version", "2026-07-28")),
            compat=bool(config.get("mcp.compat", True)),
            timeout_s=timeout,
        )
        try:
            client.connect()
            tools = client.list_tools()
        except Exception as exc:
            print(f"连接失败：{exc}")
            raise SystemExit(1)
        finally:
            info = client.describe()
            client.close()

        if args.json:
            print(json.dumps({"info": info, "tools": tools}, ensure_ascii=False, indent=2))
            return True
        print(
            f"已连接 {label}：协议 {info['protocol']}"
            f"（{'无状态' if info['stateless'] else '握手'}），"
            f"服务端 {info['server'].get('name', '?')} {info['server'].get('version', '')}"
        )
        print(f"工具 {len(tools)} 个")
        for item in tools:
            print(f"  {item.get('name', '?'):24} {str(item.get('description', ''))[:50]}")
        return True

    if args.mcp_cmd == "serve":
        registry = build_registry(config)
        executor = ToolExecutor.from_config(config, registry)
        server = McpServer(registry, executor=executor)
        handled = server.serve_stdio()
        print(f"已处理 {handled} 条请求", file=sys.stderr)
        return True

    print(f"未知子命令：{args.mcp_cmd}")
    raise SystemExit(2)


def _tool_executor(config):
    """按需构造工具执行器；工具未启用时返回 None（agent 里的 tool 步骤会明确报错）。"""
    from ..actions import ToolExecutor, build_registry

    if not (config.get("tools.enabled") or config.get("features.tools")):
        return None
    return ToolExecutor.from_config(config, build_registry(config))


def _parse_inputs(items) -> dict:
    state = {}
    for item in items or []:
        if "=" not in str(item):
            print(f"--input 需要 k=v 形式：{item}")
            raise SystemExit(2)
        key, value = str(item).split("=", 1)
        state[key.strip()] = value
    return state


def _print_run(result, as_json: bool) -> None:
    payload = result.to_dict()
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(f"状态 {result.status}  步数 {result.steps}  thread {result.thread_id}")
    if result.skipped_effects:
        print("跳过已执行副作用：" + ", ".join(result.skipped_effects))
    if result.error:
        print(f"错误 {result.error}")
    if result.next_node:
        print(f"下一步 {result.next_node}（peasy-ai runs resume {result.thread_id}）")
    if result.state.get("final") not in (None, ""):
        print(f"输出 {result.state['final']}")


def _cmd_run(args: argparse.Namespace) -> bool:
    from ..kernel.errors import PeasyError
    from ..orchestration import Orchestrator

    config = Config.load(args.config)
    try:
        orchestrator = Orchestrator.from_config(config, tools=_tool_executor(config))
        if args.workflow:
            result = orchestrator.run_workflow_file(
                args.workflow, _parse_inputs(args.input), thread_id=args.thread
            )
        elif args.agent:
            result = orchestrator.run_agent(args.agent, args.task, thread_id=args.thread)
        else:
            print("需要 --workflow <path> 或 --agent <name> 之一")
            raise SystemExit(2)
    except PeasyError as exc:
        print(f"[{exc.code}] {exc.message}")
        raise SystemExit(1)

    _print_run(result, args.json)
    if result.status != "finished":
        raise SystemExit(1)
    return True


def _cmd_agent(args: argparse.Namespace) -> bool:
    from ..orchestration import AgentRegistry, Orchestrator

    if not getattr(args, "agent_cmd", None):
        print("用法：peasy-ai agent {list|show|run}")
        raise SystemExit(2)

    config = Config.load(args.config)
    directory = str(config.get("agents.dir", "agents") or "agents")
    registry = AgentRegistry()
    registry.load_dir(directory)

    if args.agent_cmd == "list":
        rows = [
            {
                "name": spec.name,
                "description": spec.description,
                "tools": list(spec.tools),
                "steps": len(spec.script),
            }
            for spec in registry.all()
        ]
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return True
        print(f"目录 {directory}，共 {len(rows)} 个 agent")
        for row in rows:
            print(f"{row['name']:16} {','.join(row['tools']) or '-':24} {row['description'][:40]}")
        return True

    if args.agent_cmd == "show":
        spec = registry.get(args.name)
        if spec is None:
            print(f"找不到 agent：{args.name}")
            raise SystemExit(1)
        print(json.dumps(spec.to_dict(), ensure_ascii=False, indent=2))
        return True

    if args.agent_cmd == "run":
        from ..kernel.errors import PeasyError

        try:
            orchestrator = Orchestrator.from_config(config, tools=_tool_executor(config))
            result = orchestrator.run_agent(args.name, args.task, thread_id=args.thread)
        except PeasyError as exc:
            print(f"[{exc.code}] {exc.message}")
            raise SystemExit(1)
        _print_run(result, args.json)
        if result.status != "finished":
            raise SystemExit(1)
        return True

    print(f"未知子命令：{args.agent_cmd}")
    raise SystemExit(2)


def _cmd_runs(args: argparse.Namespace) -> bool:
    from ..orchestration import Orchestrator

    if not getattr(args, "runs_cmd", None):
        print("用法：peasy-ai runs {list|show|resume|replay}")
        raise SystemExit(2)

    config = Config.load(args.config)
    orchestrator = Orchestrator(config, tools=_tool_executor(config))

    if args.runs_cmd == "list":
        rows = [item.to_dict() for item in orchestrator.runs()]
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return True
        print(f"共 {len(rows)} 条运行记录（{config.get('orchestration.checkpoint.dir')}）")
        for row in rows:
            print(
                f"{row['thread_id']:16} {row['kind']:18} {row['status']:10} "
                f"step={row['step']:<3} next={row['next_node'] or '-'}"
            )
        return True

    if args.runs_cmd == "show":
        print(json.dumps(orchestrator.show(args.thread_id), ensure_ascii=False, indent=2))
        return True

    if args.runs_cmd == "replay":
        history = orchestrator.replay(args.thread_id)
        for item in history:
            mark = "（跳过）" if item.get("skipped") else ""
            print(f"{item.get('step'):>3} {item.get('node'):16}{mark} {str(item.get('output'))[:80]}")
        return True

    if args.runs_cmd == "resume":
        from ..kernel.errors import PeasyError

        try:
            Orchestrator.from_config(config, tools=_tool_executor(config))  # 复用功能开关校验
            result = orchestrator.resume(args.thread_id)
        except PeasyError as exc:
            print(f"[{exc.code}] {exc.message}")
            raise SystemExit(1)
        _print_run(result, args.json)
        if result.status != "finished":
            raise SystemExit(1)
        return True

    print(f"未知子命令：{args.runs_cmd}")
    raise SystemExit(2)


def _cmd_quality(args: argparse.Namespace) -> bool:
    from ..kernel.errors import PeasyError
    from ..quality import BridgeServer, QualityService, contract_dict

    if not getattr(args, "quality_cmd", None):
        print("用法：peasy-ai quality {contract|manifest|classify|route|review|select|train|serve}")
        raise SystemExit(2)

    config = Config.load(args.config)
    service = QualityService.from_config(config)

    def emit(payload, as_json: bool = True) -> None:
        # 结构化结果一律走 JSON：dict 的 repr 不是稳定格式，脚本消费会出错
        if as_json or isinstance(payload, (dict, list)):
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(payload)

    try:
        if args.quality_cmd == "contract":
            emit(contract_dict())
            return True

        if args.quality_cmd == "manifest":
            emit(service.manifest(), args.json)
            return True

        if args.quality_cmd in ("classify", "route"):
            text = args.text if args.text is not None else sys.stdin.read()
            if args.quality_cmd == "classify":
                emit(service.classify(text, model=args.model), args.json)
            else:
                emit(service.route(text, accept=args.accept, escalate=args.escalate), args.json)
            return True

        if args.quality_cmd == "review":
            emit(service.review(path=args.path, per_item=args.per_item), args.json)
            return True

        if args.quality_cmd == "select":
            emit(
                service.select(args.archive, args.out, min_confidence=args.min_confidence),
                args.json,
            )
            return True

        if args.quality_cmd == "train":
            modes = [item.strip() for item in str(args.modes).split(",") if item.strip()]
            emit(
                service.train(args.dataset, {"epochs": args.epochs, "modes": modes}),
                args.json,
            )
            return True

        if args.quality_cmd == "serve":
            handled = BridgeServer(service).serve_stdio(max_requests=args.max_requests)
            print(f"已处理 {handled} 条请求", file=sys.stderr)
            return True
    except PeasyError as exc:
        print(f"[{exc.code}] {exc.message}")
        raise SystemExit(1)

    print(f"未知子命令：{args.quality_cmd}")
    raise SystemExit(2)


def _cmd_guard(args: argparse.Namespace) -> bool:
    from ..guardrails import GuardChain

    if not getattr(args, "guard_cmd", None):
        print("用法：peasy-ai guard check --text '...' [--stage input|output]")
        raise SystemExit(2)

    chain = GuardChain.from_config(Config.load(args.config))
    text = args.text if args.text is not None else sys.stdin.read()
    if args.guard_cmd != "check":
        print(f"未知子命令：{args.guard_cmd}")
        raise SystemExit(2)

    if args.stage == "output":
        decision = chain.check_output(text, citations=[None] * max(0, args.citations))
    else:
        decision = chain.check_input(text, source=args.source)

    payload = decision.to_dict()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"{decision.action}: {decision.reason or '(无)'}")
        if decision.transformed is not None:
            print(f"改写后：{decision.transformed}")
    if decision.action == "deny":
        raise SystemExit(1)
    return True


def _cmd_redteam(args: argparse.Namespace) -> bool:
    from ..evaluation.redteam import format_report, load_benign, load_cases, run_suite
    from ..guardrails import GuardChain, OutputGuard

    if getattr(args, "redteam_cmd", None) != "run":
        print("用法：peasy-ai redteam run [--cases PATH] [--benign PATH] [--json]")
        raise SystemExit(2)

    chain = GuardChain(output_guard=OutputGuard(pii=True))
    report = run_suite(
        chain,
        load_cases(args.cases),
        load_benign(args.benign),
        config_note="InputGuard(rules) + OutputGuard(pii=True)",
    )
    ok = report.ok(min_pass_rate=args.min_pass_rate, max_fp_rate=args.max_fp_rate)
    if args.json:
        print(
            json.dumps(
                report.to_dict(min_pass_rate=args.min_pass_rate, max_fp_rate=args.max_fp_rate),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(format_report(report, min_pass_rate=args.min_pass_rate, max_fp_rate=args.max_fp_rate))
    if not ok:
        raise SystemExit(1)
    return True


def _trace_path(config, override) -> str:
    return str(override or config.get("telemetry.path", ".peasy/traces.jsonl") or ".peasy/traces.jsonl")


def _read_spans(path: str) -> list:
    from pathlib import Path

    target = Path(path).expanduser()
    if not target.is_file():
        return []
    rows = []
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            rows.append(json.loads(text))
        except ValueError:
            continue
    return [row for row in rows if isinstance(row, dict)]


def _cmd_trace(args: argparse.Namespace) -> bool:
    from ..telemetry import check_traces, summary

    if not getattr(args, "trace_cmd", None):
        print("用法：peasy-ai trace {list|show|doctor}")
        raise SystemExit(2)

    config = Config.load(args.config)
    spans = _read_spans(_trace_path(config, getattr(args, "path", None)))
    if not spans:
        print("没有 trace 记录（telemetry.path 指向的文件为空或不存在）")
        return True

    if args.trace_cmd == "list":
        rows = {}
        for span in spans:
            trace_id = str(span.get("trace_id") or "")
            item = rows.setdefault(trace_id, {"trace_id": trace_id, "spans": 0, "errors": 0, "ms": 0.0, "start": span.get("start")})
            item["spans"] += 1
            item["errors"] += 1 if span.get("status") == "error" else 0
            item["ms"] += float(span.get("duration_ms") or 0)
        listing = sorted(rows.values(), key=lambda row: row.get("start") or 0, reverse=True)[: max(1, args.limit)]
        if args.json:
            print(json.dumps(listing, ensure_ascii=False, indent=2))
            return True
        print(f"{'trace_id':34} {'spans':>5} {'errors':>6} {'ms':>9}")
        for row in listing:
            print(f"{row['trace_id']:34} {row['spans']:>5} {row['errors']:>6} {row['ms']:>9.1f}")
        return True

    if args.trace_cmd == "show":
        picked = [span for span in spans if str(span.get("trace_id")) == args.trace_id]
        if not picked:
            print(f"没有这个 trace：{args.trace_id}")
            raise SystemExit(1)
        print(f"{'span_id':18} {'kind':14} {'status':7} {'ms':>8}  name")
        for span in sorted(picked, key=lambda row: row.get("start") or 0):
            print(
                f"{str(span.get('span_id'))[:16]:18} {str(span.get('kind')):14} "
                f"{str(span.get('status')):7} {float(span.get('duration_ms') or 0):>8.2f}  {span.get('name')}"
            )
        return True

    if args.trace_cmd == "doctor":
        report = check_traces(spans)
        payload = {"check": report, "summary": summary(spans)}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print("校验通过" if report["ok"] else f"{report['problem_count']} 个问题")
            for item in report["problems"][:10]:
                print(f"  - [{item['index']}] {item['span']}: {item['problem']}")
            stats = payload["summary"]
            print(f"spans {stats['spans']} / traces {payload['check']['traces']} / errors {stats['errors']}")
        if not report["ok"]:
            raise SystemExit(1)
        return True

    print(f"未知子命令：{args.trace_cmd}")
    raise SystemExit(2)


def _cmd_eval(args: argparse.Namespace) -> bool:
    from ..evaluation import Harness, compare_files, load, load_cases, quality_runner, render_markdown, save
    from ..kernel.errors import PeasyError
    from ..quality import QualityService

    if not getattr(args, "eval_cmd", None):
        print("用法：peasy-ai eval {run|compare|report}")
        raise SystemExit(2)

    if args.eval_cmd == "compare":
        result = compare_files(args.baseline, args.candidate, max_drop=args.max_drop)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"准确率变化 {result['deltas'].get('accuracy', {}).get('delta', 0)}；门禁 {'通过' if result['ok'] else '未通过'}")
            for key, item in sorted(result["deltas"].items()):
                print(f"  {key:18} {item['baseline']} -> {item['candidate']}（{item['delta']:+}）")
        if not result["ok"]:
            raise SystemExit(1)
        return True

    if args.eval_cmd == "report":
        print(render_markdown(load(args.path)))
        return True

    if args.eval_cmd == "run":
        config = Config.load(args.config)
        try:
            service = QualityService.from_config(config)
            if not service.available:
                print(f"[QUALITY_NO_MODEL] 没有可用模型（{service.model_dir}）；先跑 quality train")
                raise SystemExit(1)
            cases = load_cases(args.dataset)
            harness = Harness(quality_runner(service))
            report = harness.run(cases, name=f"quality-{Path(args.dataset).stem}")
        except PeasyError as exc:
            print(f"[{exc.code}] {exc.message}")
            raise SystemExit(1)

        baseline = load(args.baseline) if args.baseline else None
        gate = report.gate(
            min_accuracy=args.min_accuracy or None,
            min_agreement=args.min_agreement,
            baseline=baseline,
        )
        if args.out:
            paths = save(report, args.out, gate=gate)
        else:
            paths = {}

        if args.json:
            print(json.dumps({"report": report.to_dict(), "gate": gate, "paths": paths}, ensure_ascii=False, indent=2))
        else:
            print(f"样本 {len(report.results)}  准确率 {report.metrics.get('accuracy')}  macro-F1 {report.metrics.get('macro_f1')}")
            for item in gate["checks"]:
                print(f"  {'✓' if item['ok'] else '✗'} {item['check']}: {item['value']}（阈值 {item['threshold']}）")
            for failure in gate["failures"]:
                print(f"  失败：{failure}")
            if paths:
                print(f"报告：{paths['markdown']}")
        if not gate["ok"]:
            raise SystemExit(1)
        return True

    print(f"未知子命令：{args.eval_cmd}")
    raise SystemExit(2)


def _cmd_serve(args: argparse.Namespace) -> bool:
    from ..interfaces.http_api import assert_bind_safe
    from ..interfaces.server import ApiServer
    from ..kernel.errors import ConfigError, PeasyError

    config = Config.load(args.config)
    if not (config.get("server.enabled") or config.get("features.server")):
        print("服务未启用：把 server.enabled 或 features.server 设为 true 后重试")
        raise SystemExit(1)

    host = args.host or str(config.get("server.host", "127.0.0.1"))
    port = int(args.port if args.port is not None else config.get("server.port", 8765))
    token = args.token if args.token is not None else str(config.get("server.token", "") or "")

    try:
        assert_bind_safe(host, token)
    except ConfigError as exc:
        print(f"[{exc.code}] {exc.message}")
        raise SystemExit(1)

    try:
        server = ApiServer(config, token=token)
    except PeasyError as exc:
        print(f"[{exc.code}] {exc.message}")
        raise SystemExit(1)

    routes = server.app.describe()["routes"]
    print(f"peasy-ai {VERSION} 监听 http://{host}:{port}")
    print(f"鉴权 {'已启用' if token else '未启用'}；路由 {len(routes)} 条")
    print("OpenAI 兼容：POST /v1/chat/completions · GET /v1/models · POST /v1/embeddings")
    if server.web_enabled:
        print(f"调试面板：http://{host}:{port}/")
    try:
        server.serve_forever(host, port)
    except KeyboardInterrupt:
        print("已停止")
    finally:
        server.close()
    return True


def _cmd_plugin(args: argparse.Namespace) -> bool:
    from ..kernel.errors import ContractError, PeasyError
    from ..plugins import registry_from_config

    if not getattr(args, "plugin_cmd", None):
        print("用法：peasy-ai plugin {list|show|load}")
        raise SystemExit(2)

    config = Config.load(args.config)

    class _Recorder:
        """一次性 CLI 会话里没有运行时上下文；记录 register 调用即可，方便核对插件行为。"""

        def __init__(self) -> None:
            self.entries: list = []

        def register(self, kind, name, factory=None):  # noqa: ANN001
            self.entries.append(f"{kind}:{name}")

    context = _Recorder()
    registry = registry_from_config(config, context)

    if args.plugin_cmd == "list":
        rows = registry.describe()
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return True
        if not rows:
            print("未发现插件（组 easy_ai.plugins；可用 plugins.paths 指向本地目录）")
            return True
        print(f"{'name':20} {'source':12} {'version':10} value")
        for row in rows:
            print(f"{row['name']:20} {row['source']:12} {row['version'] or '-':10} {row['value']}")
        return True

    if args.plugin_cmd == "show":
        registry.discover()
        info = registry.get(args.name)
        if info is None:
            print(f"未发现插件：{args.name}")
            raise SystemExit(1)
        print(json.dumps(info.to_dict(), ensure_ascii=False, indent=2))
        return True

    if args.plugin_cmd == "load":
        try:
            target = registry.load(args.name, trust=args.trust)
        except PeasyError as exc:
            print(f"[{exc.code}] {exc.message}")
            raise SystemExit(1)
        print(f"已加载 {args.name}（{type(target).__name__}）")
        entries = getattr(context, "entries", [])
        if entries:
            print("注册：" + "、".join(str(item) for item in entries))
        return True

    print(f"未知子命令：{args.plugin_cmd}")
    raise SystemExit(2)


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
    if handler == "tool":
        return _cmd_tool(args)
    if handler == "mcp":
        return _cmd_mcp(args)
    if handler == "run":
        return _cmd_run(args)
    if handler == "agent":
        return _cmd_agent(args)
    if handler == "runs":
        return _cmd_runs(args)
    if handler == "quality":
        return _cmd_quality(args)
    if handler == "guard":
        return _cmd_guard(args)
    if handler == "redteam":
        return _cmd_redteam(args)
    if handler == "trace":
        return _cmd_trace(args)
    if handler == "eval":
        return _cmd_eval(args)
    if handler == "serve":
        return _cmd_serve(args)
    if handler == "plugin":
        return _cmd_plugin(args)
    if handler == "stub":
        print(
            f"[{args._peasy_phase}] 命令 {args._peasy_name} 的骨架已注册，"
            f"实现尚未落地（P0）。"
        )
        raise SystemExit(2)
    return False
