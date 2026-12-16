# 基于 LangGraph 的 Agentic RAG 文档问答系统

[![CI](https://github.com/banx1a/LangGraph-RAG/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/banx1a/LangGraph-RAG/actions/workflows/ci.yml)

一个面向校园制度、实验室安全与开源教材的文档问答项目。用 LangGraph 把问题路由、查询改写、混合检索、文档评分和生成/拒答组织成状态图，支持多轮会话、引用溯源、Gradio 前端、FastAPI 和 Docker 部署。语料是 5 篇 PDF（1118 页），附带 40 题检索消融和 RAGAS 答案评测。

## 功能

- 问题路由：用结构化输出把问题分为 `rag`、`chat`、`meta`。闲聊和“我刚才问了什么”不经过检索，直接根据会话历史回答。
- Agentic RAG：`rewrite → retrieve → grade → generate/no_answer`。文档不相关时改写查询重试，最多两轮。
- 混合检索：BGE-M3 dense + jieba/BM25，RRF 融合后还原父块，再交给 bge-reranker-v2-m3 重排；重排失败时回退到 RRF。
- 父子分块：子块 500 字、重叠 100 用于检索；父块 2000 字、重叠 200 用于生成。
- 引用与拒答：回答带文件名、1-based 页码、分类和片段；资料不足时明确拒答。
- 会话与工程：SQLite checkpointer 按 `session_id` 保存多轮上下文，Prompt 保留最近 3 轮；FastAPI、Swagger、Docker Compose、Gradio、80 个 pytest 测试和 CI。
- 部署与安全：`X-Request-ID` 和 JSON 日志、可选的 API Key 鉴权/限流、`/health` 索引健康检查。

## 架构

```mermaid
flowchart TD
    UI[Gradio UI] --> API[FastAPI /chat]
    API --> ROUTE[route_question]
    ROUTE -->|chat / meta| DIRECT[direct_answer]
    ROUTE -->|rag| REWRITE[rewrite]
    REWRITE --> RETRIEVE[retrieve]
    RETRIEVE --> GRADE[grade]
    GRADE -->|相关| GEN[generate]
    GRADE -->|不相关且未达上限| REWRITE
    GRADE -->|达到上限| NA[no_answer]
    DIRECT --> OUT[回答 + route + citations]
    GEN --> OUT
    NA --> OUT
```

`retrieve` 内部依次做 dense + BM25 检索、RRF 融合、父块还原和 rerank。鉴权与限流只作用于 `/chat`，`/health` 公开。多轮状态由 SQLite checkpointer 持久化，容器重启后同一 `session_id` 仍可继续对话。

## 技术栈

| 方向 | 选型 |
|---|---|
| 编排 | LangGraph 1.2 `StateGraph`、条件边、SQLite checkpointer |
| 模型调用 | LangChain 1.4、DeepSeek（也支持 Ollama） |
| 检索 | Qdrant local、`BAAI/bge-m3`（1024 维，COSINE）、jieba + BM25、`BAAI/bge-reranker-v2-m3`（CPU CrossEncoder） |
| 存储 | SQLite（父块 + 会话）、Qdrant 本地文件 |
| 服务 | FastAPI、uvicorn、Pydantic、Gradio |
| 工程 | pytest、GitHub Actions、Docker Compose、Python 3.11 |

## 快速开始

### 环境

推荐 Python 3.11（与 Docker/CI 一致；本项目也在 Python 3.13 下运行过）。

```powershell
git clone https://github.com/banx1a/LangGraph-RAG.git
cd LangGraph-RAG
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-ui.txt
```

`requirements-dev.txt` 用于测试；`requirements-ui.txt` 只装本地 Gradio 前端依赖，不进入 API 镜像和 CI。RAGAS 评测使用独立的 `.venv-eval`，依赖见 [requirements-eval.txt](requirements-eval.txt)。

### 下载模型

项目默认离线加载本地模型，不在运行时访问 HuggingFace。可以用 ModelScope 或 HuggingFace 下载：

```powershell
python -m pip install modelscope
modelscope download --model BAAI/bge-m3 --local_dir models/bge-m3
modelscope download --model BAAI/bge-reranker-v2-m3 --local_dir models/bge-reranker-v2-m3
```

两个模型合计约 4.5GB。只在本地运行、先跑通流程时可以只下 BGE-M3，并在 `.env` 中设置 `RERANK_ENABLED=false`，检索会退化为 RRF；Docker Compose 里的 `RERANK_ENABLED` 固定为 `true`，需要时得直接改 `docker-compose.yml`。下面的配置示例把模型放在项目内的 `models/`，也可以改成你本机的其他路径。

### 准备 PDF

把 5 篇 PDF 放进 `data/`，文件名需与 [data/README.md](data/README.md) 中列出的名称一致。原始 PDF 不随仓库提交，消融评测的 `gold_pages` 依赖这 5 篇文档。

### 配置 `.env`

```powershell
Copy-Item .env.example .env
```

编辑 `.env`，填入自己的 API Key，并按实际模型位置调整路径：

```dotenv
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-flash
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com

DENSE_MODEL=./models/bge-m3
RERANK_MODEL=./models/bge-reranker-v2-m3
RERANK_ENABLED=true

# Docker Compose 使用的宿主机路径（容器内分别挂到 /models/bge-m3、/models/reranker）
BGE_M3_MODEL_PATH=./models/bge-m3
RERANKER_PATH=./models/bge-reranker-v2-m3

API_AUTH_ENABLED=false
API_KEYS=
RATE_LIMIT_PER_MINUTE=30
CHAT_MAX_CONCURRENCY=1
```

`LLM_MODEL` 填模型服务商支持的模型名：模板里的 `deepseek-flash` 是本项目的实测值，DeepSeek 官方 API 也可以填 `deepseek-chat`。使用 Ollama 时把 `LLM_PROVIDER` 改为 `ollama`，并填写 `LLM_MODEL`、`OLLAMA_BASE_URL`。

开启 API 鉴权时把 `API_AUTH_ENABLED` 设为 `true`，在 `API_KEYS` 填一个或多个英文逗号分隔的 Key；开启鉴权但未配置 Key 会在启动时报错。Gradio 前端还要在 `.env` 填 `RAG_API_KEY`，取 `API_KEYS` 中的一个。`/health` 始终公开，它会校验本地索引和 manifest，失败时返回 `503`。

### 初始化并启动

```powershell
python scripts/init_project.py --start
```

脚本会检查 `.env`、PDF、模型路径和 `storage/` 索引（Qdrant、父块 SQLite、BM25、manifest）。缺少索引或校验不通过时，按 `PDF → 父子块 → BM25 → Qdrant` 构建，并写入 `storage/index_manifest.json`；已有且通过检查的索引会复用。种子语料约 1118 页，BGE-M3 在 CPU 上首次构建索引约需 20 分钟。`storage/` 是本地与 Docker 共用的唯一索引根目录，路径可用 `QDRANT_DIR`、`PARENT_DB`、`BM25_CORPUS`、`INDEX_MANIFEST` 覆盖。

常用参数：

```powershell
python scripts/init_project.py            # 只检查并按需构建 storage/ 索引
python scripts/init_project.py --reindex  # 强制重建索引
python scripts/init_project.py --start    # 初始化后在当前终端启动 API
```

也可以手动启动：

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --workers 1
```

然后打开 Swagger：<http://127.0.0.1:8000/docs>。Qdrant local 和 SQLite 不支持多进程访问，必须保持单 worker。

### Docker Compose（可选）

镜像只包含代码和依赖，模型、PDF、索引通过 volume 挂载，`.env` 在运行时注入。先完成上面的索引初始化，把 `.env` 里的 `BGE_M3_MODEL_PATH` / `RERANKER_PATH` 设为宿主机模型路径，然后执行：

```powershell
docker compose up -d --build
docker compose ps
```

服务入口仍是 <http://127.0.0.1:8000/docs>。首次问答需要加载 BGE-M3 和 reranker，约 20–25 秒，后续请求会复用模型。构建、排错和内存说明见 [DOCKER.md](DOCKER.md)。

## API

`GET /health` 公开访问，返回服务状态、集合名、当前 LLM 和索引检查结果。它只检查本地文件与 manifest，不加载模型，也不触发检索：

```json
{"status":"ok","collection":"rag_v2_parent_child_bge_m3","model":"deepseek-flash","checks":{"qdrant":true,"parent_db":true,"bm25":true,"manifest":true}}
```

任一检查失败时返回 HTTP `503`，`status` 为 `unavailable`，`checks` 标出失败项。

`POST /chat` 请求体：

```json
{"session_id":"demo","question":"实验室发生火灾应该怎么处理？"}
```

开启鉴权后，请求还需带上 `X-API-Key: <key>` 请求头；`/health` 不需要鉴权。

响应字段示例：

```json
{
  "answer": "实验室发生火灾时应先疏散人员并拨打 119……",
  "citations": [
    {
      "index": 1,
      "source": "09_上海商学院实验室安全手册.pdf",
      "page": 460,
      "category": "lab_safety",
      "snippet": "……"
    }
  ],
  "route": "rag",
  "query": "实验室火灾处理流程",
  "retry_count": 1,
  "latency_ms": 12345
}
```

以上是结构示例，具体答案、页码和耗时会随语料与模型变化。`page` 是面向用户的 1-based 页码；`citations` 为空表示本次没有使用检索文档，例如闲聊或元问题。

Windows PowerShell 发送中文时需显式指定 UTF-8，或直接使用 Swagger：

```powershell
$body = @{
  session_id = "demo"
  question = "实验室发生火灾应该怎么处理？"
} | ConvertTo-Json

$resp = Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/chat" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body $body
$resp | ConvertTo-Json -Depth 5
```

启用鉴权时，在 `Invoke-RestMethod` 中加上 `-Headers @{ "X-API-Key" = $env:RAG_API_KEY }`。同一个 `session_id` 下先问域内问题，再问“我刚才问了什么？”：第二次请求的 `route` 应为 `meta`、`citations` 为空，回答基于 SQLite checkpointer 中的历史；新会话里说“你好”则走 `chat`，同样不触发检索。

### 鉴权、限流与输入限制

- 鉴权：`API_AUTH_ENABLED=true` 时，`/chat` 必须带 `X-API-Key`；缺失或错误统一返回 `401`（`WWW-Authenticate: ApiKey`）。`API_KEYS` 支持多个 Key 轮换，比较使用常量时间。开启鉴权但 `API_KEYS` 为空时启动失败，依赖层也会兜底返回 `503`。鉴权失败前会先按客户端 IP 检查独立的 `auth-fail` 限流桶，频繁试探返回 `429`；通过鉴权的请求按 Key 指纹分桶。
- 限流：每个身份每 60 秒最多 `RATE_LIMIT_PER_MINUTE` 次请求，默认 30。开启鉴权时按 Key 指纹分桶，关闭时按客户端 IP 分桶；超限返回 `429`，带 `Retry-After` 和 `X-RateLimit-Limit` / `X-RateLimit-Remaining` / `X-RateLimit-Reset`。限流器按 LRU 维护，最多保留 4096 个桶；达到上限时先清理过期桶，再淘汰最久未使用的桶。
- 并发：`/chat` 同时只执行 1 个请求（`CHAT_MAX_CONCURRENCY` 仅接受 1，其他值启动时报错）。槽位被占用时返回 `503` 和 `Retry-After: 5`，并退回本次已占用的限流配额。这保护的是 CPU 上的 BGE-M3 / reranker 以及单进程的 Qdrant / SQLite。
- 输入：`question` 最长 2000 字符，`session_id` 最长 128 字符；首尾空白会先被 strip，纯空白返回 `422`。
- 限流桶和并发信号量都在进程内，当前单 worker 部署；以后改为多 worker 时需要共享限流存储。

## Gradio 前端

前端代码在 [ui/gradio_app.py](ui/gradio_app.py)，是只通过 HTTP 调用 FastAPI 的薄客户端：不加载 BGE-M3 / reranker，也不直接访问 Qdrant / SQLite。API Key 只在 UI 进程服务端读取，不会暴露给浏览器。UI 启动时只从项目根 `.env` 加载 `RAG_API_KEY`、`RAG_API_URL`、`RAG_REQUEST_TIMEOUT` 三个白名单变量，进程环境变量优先，不读取 `DEEPSEEK_API_KEY` 等后端密钥。

先保持 FastAPI 运行，再开一个终端：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ui.txt
python ui\gradio_app.py
```

打开 <http://127.0.0.1:7860>。UI 默认只监听 `127.0.0.1`；显式设置 `GRADIO_SERVER_NAME=0.0.0.0` 才会对外暴露，`GRADIO_SHARE=true` 可生成 Gradio 公网链接。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RAG_API_URL` | `http://127.0.0.1:8000` | FastAPI 地址；API / UI 分容器部署时可设为如 `http://rag-api:8000` |
| `RAG_API_KEY` | 空 | 开启 API 鉴权时发送 `X-API-Key`；只在 UI 进程服务端读取 |
| `RAG_REQUEST_TIMEOUT` | `180` | 单次问答等待秒数；首次加载模型可能需要 20–60 秒 |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | UI 监听地址 |
| `GRADIO_SERVER_PORT` | `7860` | UI 端口 |
| `GRADIO_SHARE` | `false` | 是否生成 Gradio 公网链接 |

页面支持聊天、多轮会话、新对话、引用面板，以及本轮 `route`、改写后的 `query`、`retry_count`、`latency_ms` 和 `X-Request-ID`。每个浏览器会话用 `gr.State` 保存一个 UUID `session_id`；新对话会重置页面记录并生成新的 `session_id`，旧会话仍保存在 API 侧 SQLite 中。API 未启动、超时、鉴权失败、限流（429）、服务繁忙（503）等错误会显示中文提示；页面不显示堆栈，保留原对话并把问题放回输入框。

## 测试与 CI

```powershell
python -m pytest
```

当前共 80 个测试，不调用真实 LLM，也不要求本地存在模型文件。覆盖分块与 BM25、RRF 和混合检索父块还原、重排失败回退、路由与评分容错、编译图集成（多轮状态、meta 不检索、重试拒答、节点降级）、引用构建、API 契约与 `/health`、日志与脱敏、鉴权/限流/并发、索引 manifest、初始化脚本和 Gradio 客户端（使用 `httpx.MockTransport`）。

CI 配置在 [.github/workflows/ci.yml](.github/workflows/ci.yml)：push 到 `main` / `v4` 和 Pull Request 时，在 Ubuntu + Python 3.11 上安装 CPU 版 PyTorch，再运行完整 pytest。Gradio 页面本身不进入 CI，轻量 HTTP 客户端测试会随 pytest 执行。

## 检索消融评测

在 5 篇 PDF（1118 页）上构造 40 道题（35 可回答 + 5 不可回答），`top_k=5`。下表是 2026-12-16 按当前 `eval/run_eval.py` 重跑的结果：脚本复用生产 `retriever` 的 `rrf_fuse` / `restore_parents` 和 `rerank_documents`，rerank 候选数为 `FUSION_TOP_K=20`，每个父块最多 2000 字（`RERANK_DOC_CHARS`）。

| 模式 | File Recall@5 | Page Recall@5 | Page MRR | P95 (ms) |
|---|---:|---:|---:|---:|
| dense | 0.686 | 0.457 | 0.353 | 140 |
| bm25 | 0.857 | 0.571 | 0.500 | 36 |
| rrf | 0.857 | 0.514 | 0.374 | 13 |
| rerank | 0.971 | 0.657 | 0.610 | 27410 |

复现命令：

```powershell
python -m eval.run_eval
```

结果解读：

- 语料中制度、规范类关键词密度高，BM25 的 Page Recall@5 明显优于 dense；dense 的优势需要靠同义改写类问题体现。
- 按等权 RRF 融合时指标低于单独 BM25，说明在这个小语料上融合权重需要校准，不能假设“混合一定更好”。
- reranker 把 Page Recall@5 从 RRF 的 0.514 提到 0.657、Page MRR 从 0.374 提到 0.610，File Recall@5 达到 0.971；但 CPU 单次增量 P95 约 27.4 秒，远高于 dense 的 0.14 秒，端到端延迟并不理想。
- rrf / rerank 的 P95 是在预先算好的 dense 和 BM25 候选上测得的增量，不是端到端响应时间；样本只有 40 题，不宜外推到大语料。这一节只衡量检索层，不代表最终回答的事实正确率。

评测说明和原始输出见 [eval/README.md](eval/README.md)，冻结基线见 [docs/eval/v3_baseline.md](docs/eval/v3_baseline.md)。

## 答案层评测（RAGAS）

在同样的 40 题上接入 RAGAS 0.4.4：35 道可回答题用 RAGAS 四指标打分，5 道无答案题单独统计拒答率。裁判 LLM 为 `deepseek-chat`（temperature=0），裁判 Embedding 为本地 BGE-M3。2026-12-16 的全量重跑使用 `--no-rerank`（本地 8GB 内存同时加载 BGE-M3 与 reranker 有内存耗尽风险），生产 Docker 配置默认开启 rerank。

| 指标 | 均值 | 有效样本 |
|---|---:|---:|
| Faithfulness | 0.5991 | 35 |
| AnswerRelevancy | 0.5102 | 35 |
| ContextPrecisionWithReference | 0.5048 | 35 |
| ContextRecall | 0.5575 | 35 |

可回答题误拒答 **17/35（48.57%）**。判据是 trace 含 `no_answer` 节点，或回答包含拒答短语；无答案题正确拒答 5/5。本次 Faithfulness 有效样本为 35/35，上次是 33/35，q26、q33 因裁判输出超长失败。低分主要不是模型幻觉，而是检索/文档评分没有把答案送进上下文：例如复旦汇编的“第 3/11 项”没有命中目录页，Think Python 的列表/元组问题召回了安全题库页面，GB/T 45654 只命中封面和参考文献。误拒答 17/35 是偏严的启发式口径：q32 给出了带引用的实质回答，只因解释中出现“资料中未找到”被计入；其中 10 道实际走到了 `no_answer` 节点。完整配置、逐题数据、低分案例和人工复核见 [docs/eval/v4_ragas.md](docs/eval/v4_ragas.md)。

评测依赖在 [requirements-eval.txt](requirements-eval.txt)，不进入 API 镜像和 CI；逐题回答与 checkpoint 不入库，报告在 `eval/reports/`。

## 项目结构

```text
app/                 FastAPI、LangGraph 状态图、检索/分块/存储、鉴权限流、日志和索引检查
scripts/init_project.py  检查环境并在 storage/ 构建索引
tests/               80 个 pytest 测试
eval/                40 题数据集、检索消融和 RAGAS 脚本
  reports/           2026-12-16 的评测报告
ui/                  Gradio 前端与 HTTP 客户端
docs/eval/           v3 冻结基线、RAGAS 报告
data/README.md       5 篇 PDF 清单
eval/questions.jsonl 评测题目与 gold_pages
Dockerfile / docker-compose.yml / DOCKER.md
```

`data/*.pdf`、`storage/`、`models/`、`.env`、`.venv*`、`checkpoints/`、`qdrant_db/`、`parent_store.sqlite3`、`bm25_corpus.jsonl`、`eval/ragas_samples.jsonl` 和 `eval/ragas_checkpoints.sqlite3` 都在 `.gitignore` 中；根目录旧的 `reports/` 也被忽略。评测报告保留在 `eval/reports/`。

## 实现说明

- 选择 Qdrant local 而不是服务端：本地文件模式不需要额外容器，适合单机演示和 Windows 开发；代价是只能单进程访问，也限制了多 worker 扩展。
- 父子块：只把子块送进向量检索和 BM25，命中后再取父块给 LLM，减少小片段缺上下文的问题，也避免直接检索大块导致语义被稀释。
- 路由使用结构化输出：LLM 返回 `{route, reason}`，解析失败或非法路由时回退到 `rag`，最坏情况下仍走原来的检索链路。
- 索引与失败边界：只保留 `storage/` 一份索引，用 `storage/index_manifest.json` 记录构建结果；模型节点（route / rewrite / grade / direct_answer / generate）失败时按固定文案降级并写 `node_fallback` 日志，检索或存储异常向上抛出，由 API 返回 `500`。
- 本地模型离线加载：启动时不访问网络，Docker 镜像保持在 2.5GB 左右，不必把约 4.5GB 的模型打进镜像。

## 已知限制与下一步

- Gradio 前端目前只在本地演示，尚未加入 Docker Compose 的独立 UI service，没有浏览器端自动化测试，也不提供流式输出。
- 这是单租户、单进程的单机项目：鉴权是项目级共享 API Key，不是多用户账号系统；`session_id` 由客户端自选，服务端不校验归属；checkpoint 无 TTL，会保存问题、回答和检索上下文；Gradio 前端无登录；本地演示默认无 TLS；RAG Prompt 未做提示词注入专门防护。服务不信任 `X-Forwarded-For`，限流按直连 TCP 客户端 IP 分桶，部署在反向代理后会共用代理 IP 的桶。
- Qdrant local 是单实例单进程，限流桶和并发信号量也在进程内；需要并发或多 worker 时，应迁移到 Qdrant Server，并把限流状态换成 Redis 等共享存储。目前已有请求 ID、结构化日志和节点 trace，还没有集中式指标/追踪后端。
- RAGAS 答案层评测显示可回答题误拒答仍偏高（自动判据 17/35，包含“实质回答但含资料不足说明”的边界样本）。下一步优先修检索/文档评分（目录页、跨语言查询、RRF 权重），并在内存充足的机器上补跑带 rerank 的对照评测。
- `/health` 只校验本地 Qdrant、父块 SQLite、BM25 和 manifest 的存在性与数量一致性，不检查 LLM API 连通性、模型文件是否可加载或检索质量；Docker Compose 的 healthcheck 仍调用该接口。
- reranker 在 CPU 上较慢，可以评估 GPU、ONNX 量化或更小的模型；语料只有 5 篇、40 题，评测结论只适用于这个小样本场景。

## 开发过程（v0 → v5）

| 版本 | 内容 |
|---|---|
| v0 | PyPDFLoader、RecursiveCharacterTextSplitter、BGE-M3、Qdrant、最小问答 |
| v1 | LangGraph 改造：查询改写、文档评分、条件重试、拒答 |
| v2 | 父子分块、BM25 + dense + RRF、bge-reranker、40 题消融评测 |
| v3 | FastAPI、SQLite checkpointer 多轮会话、Docker Compose，冻结基线 `v3.0` |
| v4 | 问题路由（rag / chat / meta）、pytest、CI、一键初始化、根 README |
| v5 | 结构化可观测性、RAGAS 答案层评测、Gradio 前端、API 鉴权/限流/并发保护、索引健康检查 |
