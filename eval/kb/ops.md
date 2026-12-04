# 运维

## doctor

doctor 报告版本、Python、配置文件、配置校验、可选依赖与能力开关，--json 输出可被管道解析。

## 配置迁移

config migrate 把 v1 配置补成 v2，保留 rules、safety 等旧键，并写入 schema_version。

## 索引构建

index build 按内容哈希增量更新，文档修改后先删除旧 chunk 再写入新 chunk，manifest 记录来源哈希。

## 记忆导出

memory export 导出指定 scope 的全部记忆，memory forget 删除前必须加 --yes，删除会写审计。

## 发布

发布使用 python -m build 生成 wheel 与 sdist，twine check 通过后上传 PyPI；MANIFEST.in 负责把 PLAN、docs、schema 打进 sdist。
