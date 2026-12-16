# v3 基线（v3.0）

- 冻结日期：2026-12-15
- 基线提交：`60e31ec`（`chore: freeze v3 baseline`）
- 基线标签：`v3.0`；基线分支：`main`
- 用途：作为 v4 改造前的可复现对照。

本文件记录 v3 的组成、检索结果和 API 契约。当前 `main` 已增加 `route_question`、`/health` 的 `checks`、API 鉴权限流等，最新状态以 [README](../../README.md) 为准。

## 系统组成

| 层 | 实现 |
|---|---|
| 文档解析 | PyPDFLoader，父子分块：父块 2000/200，子块 500/100 |
| 向量库 | Qdrant local，collection `rag_v2_parent_child_bge_m3`，BGE-M3，1024 维，COSINE |
| 关键词检索 | jieba + rank_bm25，语料 `bm25_corpus.jsonl` |
| 融合 | dense top20 + BM25 top20，RRF k=60，融合后 top20 |
| 重排 | BAAI/bge-reranker-v2-m3，CPU CrossEncoder，保留 top4 |
| 父块 | SQLite `parent_store.sqlite3`，按 `parent_id` 取回 2000 字父块 |
| Agent | LangGraph：rewrite → retrieve → grade → generate/no_answer，最多重写 2 次 |
| 多轮 | SQLite checkpointer，`session_id` / `thread_id` 隔离，history 保留最近 3 轮 |
| 服务 | FastAPI + uvicorn，`/health`、`/chat` |
| 容器 | Docker Compose，服务 `rag-api`，镜像 `langgraph-rag:v3` |

## 语料与索引

- 5 篇 PDF：清华学籍、复旦管理、上海商学院实验室安全手册、Think Python 2e、GBT 45654-2025。
- 1118 页，2252 个 v0 chunk；v2 构建了 1201 个父块、1024 个子块（Qdrant v2 collection 中 1024 点）。
- v2 索引、父块和 BM25 语料均在 `storage/`；容器使用只读模型挂载和可写 storage 挂载。

## 检索消融结果（v2，40 题）

40 题（35 可回答、5 不可回答），top_k=5；Page Recall@5 使用 Qdrant metadata 的 0-based 页码。来源为 `eval/reports/ablation.md` 和 `eval/reports/ablation.json`。

| 模式 | File Recall@5 | Page Recall@5 | Page MRR | P95 (ms) |
|---|---:|---:|---:|---:|
| dense | 0.686 | 0.457 | 0.353 | 103 |
| bm25 | 0.857 | 0.571 | 0.500 | 21 |
| rrf | 0.857 | 0.514 | 0.374 | 11 |
| rerank | 0.857 | 0.600 | 0.567 | 4339 |

rrf / rerank 的 P95 是在已算好的 dense/BM25 候选上测得的增量，不是端到端延迟。当前 `main` 的 `run_eval.py` 已改为复用生产检索参数，重跑结果见 `eval/reports/ablation.md`；本表只作为 v3 冻结对照。

## v3 API 契约

### GET /health

返回 `status`、`collection`、`model`。基线示例：

```json
{"status":"ok","collection":"rag_v2_parent_child_bge_m3","model":"deepseek-flash"}
```

当前 `/health` 还返回 `checks`，索引异常时返回 `503`。

### POST /chat

请求体：

```json
{"session_id":"demo","question":"实验室发生火灾应该怎么处理？"}
```

v3 响应字段：`answer`、`citations`、`query`、`retry_count`、`latency_ms`。

- `citations` 来自最终使用的文档，含 `index` / `source` / `page` / `category` / `snippet`。
- PowerShell 5.1 发中文请求需显式使用 `Content-Type: application/json; charset=utf-8`，否则中文会乱码。
- 当前响应新增 `route` 字段，取值为 `rag` / `chat` / `meta`。

## 容器基线

- `docker compose up -d` 后容器 `langgraph-rag-v3` 为 healthy，端口 `8000:8000`。
- 镜像约 2.47 GB；容器常驻约 1.4 GB；Compose 设置 `mem_limit: 7g`。
- 启动后首次问答需要加载 BGE-M3 和 reranker，约 20–25 秒；后续请求复用已加载模型。
- v3 启动命令必须 `--workers 1`：Qdrant local 和 SQLite 本地文件不支持多进程并发访问。

## 当时的限制

- 域外闲聊也会进入检索，容易回答成“资料中未找到”；v4 增加了路由节点。
- 没有自动化测试、CI、根 README 和一键初始化脚本。
- 没有前端，只能通过 Swagger 或脚本调用。
- 没有鉴权、限流和可观测性；本地 Qdrant 仅适合单实例演示。
- CPU reranker 较慢，端到端延迟尚未基准化。

## 复现

```powershell
git checkout v3.0
.venv\Scripts\python.exe -m eval.run_eval
```

评测脚本不改变索引，结果写入 `eval/reports/ablation.json` 和 `eval/reports/ablation.md`。
