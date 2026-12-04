# 知识层

## 切块

chunk_document 优先按 Markdown 标题切块，过长小节再用固定窗口与重叠切分，chunk 带来源与内容哈希。

## BM25

BM25Index 使用倒排索引，按词频、文档长度与逆文档频率打分，支持按文档增量删除。

## SQLite

SqliteFTSIndex 把 token 串写入 FTS5 虚拟表，用 bm25 排序；标准库即可运行，适合单机中等语料。

## 融合

HybridRetriever 用 RRF 融合 BM25 与向量结果，score 累加 1/(k+rank)，避免单一召回源主导。

## 引用

format_citations 生成编号引用，render_context 拼接带编号的上下文，citation_coverage 检查答案引用了多少条命中。
