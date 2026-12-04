# 内核架构

## 注册表

Registry 保存名称到工厂的映射，支持优先级、替换保护与 entry point 发现。第三方扩展通过注册表挂载，不修改内核代码。

## 容器

Context 提供 register、resolve、require 三个入口。resolve 找不到组件时返回空实现，require 找不到时抛出 ContractError。

## 配置

Config 按默认值、用户文件、profile、环境变量、命令行覆盖的顺序合并。PEASY__MODELS__DEFAULT 这类环境变量可以覆盖嵌套键。

## 生命周期

LifecycleManager 按 requires 做拓扑排序，启动失败时逆序回滚已经启动的组件，依赖成环会直接报错。

## 事件

EventBus 支持 model.* 这样的通配主题，同步处理器按优先级执行，异步处理器投递到线程池，单个处理器异常不打断主流程。
