# 插件指南（`easy_ai.plugins`）

> 状态：entry points 发现、本地目录、allowlist、示例插件已落地（1.12.0）。
> 六篇分领域 guide 与 API reference 尚未补齐，见 `PLAN.md` §16.11 的剩余项。

## 1. 一句话

插件是**第三方扩展**：装包即被发现，但要**显式信任**才会被加载。
与 `packs`（核心自带领域包）的区别只有一条：信任来源不同。

## 2. 发现（不执行代码）

宿主扫描 entry point 组 `easy_ai.plugins`：

```toml
# 插件方的 pyproject.toml
[project.entry-points."easy_ai.plugins"]
demo = "demo_plugins:PLUGIN"
```

```bash
peasy-ai plugin list          # 只读元数据，不 import
peasy-ai plugin show demo
```

`discover()` 只读 `name / value / dist / version`，**不导入任何插件模块**——
「装了个包就执行任意代码」不该是默认行为。

本地目录用 `plugins.paths` 声明：

```yaml
plugins:
  paths: ["plugins"]      # 目录下的 *.py 会被列出（以文件名作插件名）
  allow: ["demo"]         # 只有列出的才允许加载
```

## 3. 加载（要信任）

```bash
peasy-ai plugin load demo --trust     # 单次放行
```

加载顺序：`import` → 若对象有 `register(context)` 就调用；否则若有 `setup(registry)`；
否则若可调用就当函数调用。三者都没有即报错。

拒绝的两种情况，提示都可操作：
- 不在 `plugins.allow` 且没 `--trust` → `[CONTRACT_ERROR] 插件 demo 不在 allowlist...`
- 导入失败 → 错误记在 `PluginInfo.error`，不抛栈给用户

## 4. 四种扩展点

| 类型 | 入口 | 注册到 | 示例 |
|---|---|---|---|
| provider | `register(ctx)` | `context.register("providers", name, factory)` | `examples/plugins/demo.py::DemoProvider` |
| tool | `context.register("tools", name, factory)` | 工具注册表 | `demo_tool()` |
| guard | `check(payload) -> GuardDecision` | `context.register("guards", ...)` | `DemoGuard` |
| pack | `MANIFEST` + `setup(loader)` | 包加载器 | 见 `docs/CONTRACT-quality.md` / `packs` |

最小插件：

```python
class Plugin:
    name = "demo"
    def register(self, ctx):
        ctx.register("tools", "echo", lambda: "hi")

PLUGIN = Plugin()
```

## 5. 契约与版本

- 插件**不继承**基类，靠鸭子类型；这样做的好处是插件不必跟着核心的类层次升级；
- 宿主侧版本用 `peasy-ai>=1.12,<2` 表达；破坏性变更升 2.0；
- 插件自己应声明 `name` / `version`，宿主会记录在 `plugin show` 里（本地插件暂无 version 字段）。

## 6. 安全边界（不假装是沙箱）

- 插件在**同进程**执行，等同原生代码；没有权限隔离，也不打算做；
- 能做的三件事：发现不执行、加载要显式、allowlist 兜底；
- 装了什么插件，由 `plugin list` 一眼可见——这比「运行时偷偷 import」可审计。

## 7. 测试

`tests/test_plugins.py` 覆盖：发现不 import、未信任拒绝、allowlist、导入失败记录、
本地目录加载、按文件名兜底、CLI 三条命令。插件方的最小自测：

```python
from easy_ai.plugins import PluginRegistry
registry = PluginRegistry(paths=["plugins"], trust=True)
info = registry.load("demo")
assert info is not None
```
