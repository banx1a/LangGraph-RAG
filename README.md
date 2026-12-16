# 基于 LangGraph 的 Agentic RAG 文档问答系统

![CI](../../actions/workflows/ci.yml/badge.svg?branch=main)

一个面向校园制度、实验室安全与开源教材的文档问答项目：用 **LangGraph** 将「问题路由 → 查询改写 → 混合检索 → 文档评分 → 生成 / 拒答」组织为状态图，支持多轮会话、引用溯源、Docker 部署、Gradio 前端以及 API Key 鉴权/限流/并发保护，并配有 40 题检索消融评测、RAGAS 答案层评测、结构化日志与 CI。

> 项目从 v0 的最小 RAG 逐步迭代到 v5，v3 的检索结果与 API 契约冻结在 [docs/eval/v3_baseline.md](docs/eval/v3_baseline.md)，v4 在不改动检索评测逻辑的前提下增加了问题路由、自动化测试、CI 与一键初始化；v5-p1 增加结构化可观测性、RAGAS 答案层评测、Gradio 前端与 API 鉴权/限流/并发保护。

## 功能

- **问题路由**：先用结构化输出把问题分为 `rag` / `chat` / `meta`。闲聊不检索；「我刚才问了什么？」这类元问题直接根据会话历史回答，不再被误判成「资料中未找到」。
- **Agentic RAG 闭环**：`rewrite → retrieve → grade → generate/no_answer`。文档不相关时改写查询重试，最多两轮检索，避免无限循环。
- **父子分块**：子块 500 字 / 重叠 100 用于检索，父块 2000 字 / 重叠 200 用于生成，兼顾命中精度和上下文完整性。
- **混合检索**：BGE-M3 dense 向量 + jieba / BM25 关键词检索，RRF 融合后父块去重，再交给 `bge-reranker-v2-m3` 重排；重排失败时自动回退到 RRF。
- **引用溯源**：回答携带来源文件、1-based 页码、分类与片段；无答案时明确拒答。
- **多轮会话**：LangGraph SQLite checkpointer 按 `session_id` 隔离会话，Prompt 中保留最近 3 轮历史。
- **工程化**：FastAPI + Swagger、Docker Compose、80 个 pytest 测试、GitHub Actions CI、一键初始化脚本。
- **可观测性**：`X-Request-ID` 贯穿请求与日志；JSON 结构化日志记录 route / retry / 延迟 / 节点 trace；错误响应只返回通用信息和 request_id，不泄漏内部异常。
- **索引健康检查**：`/health` 除进程存活外，还校验 Qdrant collection、父块 SQLite、BM25 语料与构建 manifest 是否齐全且相互一致（不加载模型）；任一检查失败返回 `503`。
- **Gradio 前端**：独立的薄 HTTP 客户端，支持聊天、多轮会话、新对话、引用面板与本轮检索信息展示；前端不加载模型；API Key 只在 UI 进程服务端读取并随请求发往 FastAPI，不暴露给浏览器。
- **API 安全**：可选的 `X-API-Key` 鉴权（支持多 Key 与常量时间比较）、按 Key 或客户端 IP 的内存滑动窗口限流（空桶自动清理、最多保留 4096 个桶；鉴权失败尝试也按 IP 预限流）、`/chat` 并发信号量保护；429/503 返回 `Retry-After`，并发 503 不消耗配额，鉴权失败与日志均不记录原始 Key。

## 架构

```mermaid
flowchart TD
    UI[Gradio UI :7860] --> API[FastAPI POST /chat]
    API --> SEC[鉴权 → 限流 → 并发信号量]
    SEC --> GRAPH[LangGraph StateGraph]
    GRAPH --> ROUTE[route_question]
    ROUTE -->|chat / meta| DIRECT[direct_answer]
    ROUTE -->|rag| REWRITE[rewrite_query]
    REWRITE --> HYBRID[hybrid_search]
    HYBRID --> DENSE[(Qdrant + BGE-M3)]
    HYBRID --> BM25[(jieba + BM25)]
    DENSE --> FUSION[RRF 融合 → 父块还原 → rerank]
    BM25 --> FUSION
    FUSION --> GRADE[grade_documents]
    GRADE -->|相关| GEN[generate]
    GRADE -->|不相关且未达上限| REWRITE
    GRADE -->|达到上限| NA[no_answer]
    DIRECT --> OUT[回答 + route + citations]
    GEN --> OUT
    NA --> OUT
```

多轮状态由 SQLite checkpointer 持久化，容器重启后同一 `session_id` 仍能继续对话。鉴权和限流只作用于 `/chat`，`/health` 保持公开并实际检查索引文件与 manifest。

## 技术栈

| 方向 | 选型 |
|---|---|
| 编排 | LangGraph 1.2 `StateGraph`、条件边、SQLite checkpointer |
| 模型调用 | LangChain 1.4、DeepSeek（也支持 Ollama） |
| 向量检索 | Qdrant local、`BAAI/bge-m3`（1024 维，COSINE） |
| 关键词检索 | jieba、rank-bm25 |
| 重排 | `BAAI/bge-reranker-v2-m3`（CPU CrossEncoder） |
| 存储 | SQLite（父块 + 会话）、Qdrant 本地文件 |
| 服务 | FastAPI、uvicorn、Pydantic |
| 工程化 | pytest、GitHub Actions、Docker Compose、Python 3.11 |

## 快速开始

### 1. 准备环境

推荐 Python 3.11（与 Docker/CI 一致）；本项目本地也在 Python 3.13 下验证过。

```powershell
git clone <你的仓库地址>
cd Langgraph-Rag
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-ui.txt
```

说明：`requirements-dev.txt` 用于测试，`requirements-ui.txt` 只安装本地 Gradio 前端依赖，不进入 API Docker 镜像和 CI；RAGAS 评测继续使用独立的 `.venv-eval`（见 [requirements-eval.txt](requirements-eval.txt)）。

### 2. 下载本地模型

项目已配置为**离线加载本地模型**，不依赖运行时访问 HuggingFace。可以用 ModelScope（或 HuggingFace）下载，例如：

```powershell
python -m pip install modelscope
modelscope download --model BAAI/bge-m3 --local_dir D:/models/bge-m3
modelscope download --model BAAI/bge-reranker-v2-m3 --local_dir D:/models/bge-reranker-v2-m3
```

两个模型合计约 4.5GB。如果只想先跑通流程，可以只下载 BGE-M3，并在 `.env` 中设置 `RERANK_ENABLED=false`（检索退化为 RRF，不经过重排）。

### 3. 准备 PDF 语料

把 5 篇 PDF 放进 `data/`，文件名需与 [data/README.md](data/README.md) 中列出的名称一致。原始 PDF 不随仓库提交；消融评测的题目标注依赖这 5 篇文档。

### 4. 配置 `.env`

先复制模板：

```powershell
Copy-Item .env.example .env
```

然后编辑 `.env`（不要把真实 key 提交到 Git）：

```dotenv
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-flash
DEEPSEEK_API_KEY=sk-your-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com

DENSE_MODEL=D:/models/bge-m3
RERANK_MODEL=D:/models/bge-reranker-v2-m3
RERANK_ENABLED=true

# Docker Compose 使用的宿主机路径（容器内固定挂载为 /models/bge-m3、/models/reranker）
BGE_M3_MODEL_PATH=D:/models/bge-m3
RERANKER_PATH=D:/models/bge-reranker-v2-m3

API_AUTH_ENABLED=false
API_KEYS=
RATE_LIMIT_PER_MINUTE=30
CHAT_MAX_CONCURRENCY=1
```

使用 Ollama 时把 `LLM_PROVIDER` 改为 `ollama`，并填写 `LLM_MODEL`、`OLLAMA_BASE_URL`。

`LLM_MODEL` 请填写你所使用平台支持的模型名：模板里的 `deepseek-flash` 是本项目实测值，DeepSeek 官方 API 也可以填 `deepseek-chat`。

启用 API 鉴权：把 `API_AUTH_ENABLED` 设为 `true`，并在 `API_KEYS` 填入一个或多个用英文逗号分隔的 Key；开启鉴权但未配置 Key 时会在启动阶段直接报错，不会放行请求。若同时启动 Gradio，把其中一个 Key 填到 `RAG_API_KEY`（可写在项目根 `.env`，UI 启动时只加载 `RAG_API_KEY` / `RAG_API_URL` / `RAG_REQUEST_TIMEOUT` 白名单变量）。`/health` 始终公开，便于健康检查；它会实际校验索引与 manifest，检查失败时返回 `503`。

### 5. 一键初始化并启动

```powershell
python scripts/init_project.py --start
```

脚本会依次检查 `.env`、PDF、模型路径；`storage/` 是唯一索引根目录，缺少索引或校验不通过时执行 `PDF → 父子块 → BM25 → Qdrant` 构建，并写入 `storage/index_manifest.json`。种子语料约 1118 页，BGE-M3 在 CPU 上首次构建索引约需 20 分钟；已有且校验通过的索引会自动复用。索引路径默认都位于 `storage/`，可用 `QDRANT_DIR` / `PARENT_DB` / `BM25_CORPUS` / `INDEX_MANIFEST` 覆盖。

常用参数：

```powershell
python scripts/init_project.py            # 只检查并按需构建 storage/ 索引
python scripts/init_project.py --reindex  # 强制重建索引
python scripts/init_project.py --start    # 初始化后启动本地 API
```

脚本结束后也可以手动启动（Qdrant local 和 SQLite 不支持多进程，必须保持单 worker）：

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --workers 1
```

然后打开 Swagger：<http://127.0.0.1:8000/docs>。

### 6. Docker Compose（可选）

Docker 构建只包含代码和依赖，模型、PDF、索引通过 volume 挂载，`.env` 在运行时注入。先确认本地已运行过一次初始化脚本（生成并校验了 `storage/` 索引），并在 `.env` 中把 `BGE_M3_MODEL_PATH` / `RERANKER_PATH` 改成你本机模型目录，然后：

```powershell
docker compose up -d --build
docker compose ps
```

服务入口同样是 <http://127.0.0.1:8000/docs>。第一次问答需要把 BGE-M3 和 reranker 加载进内存，约 20–25 秒；后续请求复用模型。`docker-compose.yml` 通过 `env_file: .env` 注入鉴权/限流配置，修改 `.env` 或代码后需重启或重建容器。更详细的构建、排错和内存说明见 [DOCKER.md](DOCKER.md)。

## API 示例

`GET /health` 公开访问，返回服务状态、集合名、当前 LLM 与索引检查结果（只检查本地文件/manifest，不加载模型，也不触发检索）：

```json
{"status":"ok","collection":"rag_v2_parent_child_bge_m3","model":"deepseek-flash","checks":{"qdrant":true,"parent_db":true,"bm25":true,"manifest":true}}
```

任一检查失败时返回 HTTP `503`，`status` 为 `unavailable`，`checks` 中标出失败项。

`POST /chat` 请求体：

```json
{"session_id":"demo","question":"实验室发生火灾应该怎么处理？"}
```

开启鉴权后，请求还需携带 `X-API-Key: <key>` 请求头；`/health` 不需要鉴权。

响应字段：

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

> 以上是结构示例，具体答案、页码与耗时可随语料和模型变化。`page` 是面向用户的 1-based 页码；`citations` 为空表示本次回答没有使用检索文档（如闲聊或元问题）。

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

同一个 `session_id` 下先问域内问题，再问「我刚才问了什么？」：第二次请求的 `route` 应为 `meta`、`citations` 为空，回答基于 SQLite checkpointer 中的历史；新会话里说「你好」则走 `chat`，同样不触发检索。

### 鉴权、限流与并发限制（P1-D）

- **鉴权**：`API_AUTH_ENABLED=true` 时，`/chat` 必须带 `X-API-Key`；缺失或错误统一返回 `401`（`WWW-Authenticate: ApiKey`），`API_KEYS` 支持多个 Key 轮换。`API_AUTH_ENABLED=true` 但 `API_KEYS` 为空时启动失败，接口层也会兜底返回 `503`。鉴权失败前会先按客户端 IP 检查独立的 `auth-fail` 限流桶（同样受 `RATE_LIMIT_PER_MINUTE` 约束），频繁试探返回 `429` 而不是无限的 `401`；通过鉴权的请求仍按 Key 指纹分桶。
- **限流**：每个身份每个滑动窗口（60 秒）最多 `RATE_LIMIT_PER_MINUTE` 次请求，默认 30。开启鉴权时按 Key 指纹分桶，关闭鉴权时按客户端 IP 分桶；超限返回 `429`，带 `Retry-After` 和 `X-RateLimit-Limit` / `X-RateLimit-Remaining` / `X-RateLimit-Reset`。限流器按 LRU 维护，空桶会在检查时清理，进程内最多保留 4096 个桶；达到上限时先清过期桶，再淘汰最久未使用的桶。
- **并发**：`/chat` 同时只执行 1 个请求（`CHAT_MAX_CONCURRENCY` 仅接受 1，其他值启动时直接报错）；槽位被占用时返回 `503` 和 `Retry-After: 5`，并退回本次已占用的限流配额，避免未执行的请求消耗额度。这保护的是 CPU 上的 BGE-M3 / reranker 与单进程 Qdrant / SQLite。
- **输入限制**：`question` 最长 2000 字符，`session_id` 最长 128 字符；首尾空白会先被 strip，纯空白返回 `422`。
- **状态边界**：由于 Qdrant local 和 SQLite checkpointer 仍是单进程模式，限流桶和并发信号量也放在进程内；如果以后改为多 worker，需要把限流状态迁到 Redis 等共享存储。

带鉴权的 PowerShell 调用示例：

```powershell
$headers = @{ "X-API-Key" = $env:RAG_API_KEY }
$resp = Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/chat" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Headers $headers `
  -Body $body
```

## Gradio 前端（P1-C）

前端代码在 [ui/gradio_app.py](ui/gradio_app.py)，是只通过 HTTP 调用 FastAPI 的薄客户端：不加载 BGE-M3 / reranker，也不直接访问 Qdrant / SQLite，因此不会把 API Key 发到浏览器，也不需要额外配置 CORS。UI 启动时只从项目根 `.env` 加载 `RAG_API_KEY`、`RAG_API_URL`、`RAG_REQUEST_TIMEOUT` 三个白名单变量（进程环境变量优先），不会读取 `DEEPSEEK_API_KEY` 等后端密钥。依赖单独放在 [requirements-ui.txt](requirements-ui.txt)，不进入 API 的 Docker 镜像和 CI。

### 启动

先保持 FastAPI 运行（见上一节，默认 `http://127.0.0.1:8000`），再开一个终端：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ui.txt
python ui\gradio_app.py
```

打开 <http://127.0.0.1:7860>。UI 默认只监听 `127.0.0.1`；只有显式设置 `GRADIO_SERVER_NAME=0.0.0.0` 才会对外暴露（请先评估鉴权/反向代理）。`GRADIO_SHARE=true` 可生成 Gradio 公网链接，本地演示不建议默认开启。

常用环境变量：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `RAG_API_URL` | `http://127.0.0.1:8000` | FastAPI 地址；API / UI 分容器部署时可设为如 `http://rag-api:8000` |
| `RAG_API_KEY` | 空 | 开启 API 鉴权时发送 `X-API-Key`；只在 UI 进程服务端读取，页面不显示；未设置时从项目根 `.env` 白名单加载 |
| `RAG_REQUEST_TIMEOUT` | `180` | 单次问答等待秒数；首次加载模型可能需要 20–60 秒 |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | UI 监听地址 |
| `GRADIO_SERVER_PORT` | `7860` | UI 端口 |
| `GRADIO_SHARE` | `false` | 是否生成 Gradio 公网链接 |

### 页面行为

- 提问后经 `POST /chat` 得到回答；回答下方和右侧 Accordion 都显示引用来源（文件名、1-based 页码、分类、片段）。
- 右侧信息面板显示本轮 `route`、改写后的 `query`、`retry_count`、`latency_ms` 与 `X-Request-ID`。
- 每个浏览器会话用 `gr.State` 保存一个 UUID `session_id`；同一会话支持多轮追问，例如先问「实验室发生火灾应该怎么处理？」再问「我刚才问了什么？」会走 `meta` 且不检索。
- 点击「🆕 新对话」重置聊天记录并生成新 `session_id`；旧会话历史仍保存在 API 侧 SQLite 中，但不会再被新会话读取。
- API 未启动、超时、鉴权失败、限流（429）、服务繁忙（503）或返回其他错误时，页面显示中文提示；不显示堆栈，保留原对话并把问题放回输入框。事件用 `trigger_mode="once"` 与 `concurrency_id="rag-api"` 串行化，加载期间不会重复提交。
- 本地演示环境：`.venv` 安装 Gradio UI，`.venv-eval` 只用于 RAGAS 评测，两个环境不要混用。

## 测试与 CI

```powershell
python -m pytest
```

当前共 80 个测试，覆盖分块元数据与确定性、BM25、RRF、混合检索父块还原、重排失败回退、图的条件边与评分容错、编译图集成（InMemorySaver 多轮状态、meta 不检索、重试拒答、generate 异常降级）、路由分流与回退、引用构建、API 契约与应用生命周期、`/health` 索引健康与 `503`、请求 ID / JSON 日志 / 敏感信息脱敏 / 节点 trace、Pydantic 空白输入校验、索引 manifest 读写与校验、初始化脚本的 `.env` 保护、API Key 鉴权（含预鉴权限流 `429`）/限流桶清理与上限/并发 `503` 不扣配额，以及 Gradio 薄客户端（`tests/test_ui_client.py` 使用 `httpx.MockTransport`，不需要真实 API 或模型）。测试不调用真实 LLM，也不要求本地存在模型文件。

CI 配置在 [.github/workflows/ci.yml](.github/workflows/ci.yml)：push 到 `main` / `v4` 和 Pull Request 时，在 Ubuntu + Python 3.11 上安装 CPU 版 PyTorch，再运行完整 pytest。Gradio 页面本身不进入 CI（也不安装 Gradio），但轻量 HTTP 客户端测试会随 pytest 一起执行。

## 检索消融评测

在 5 篇 PDF（1118 页）上构造 40 道题（35 可回答 + 5 不可回答），`top_k=5`：

下表为 2026-12-16 按当前 `eval/run_eval.py` 重跑的结果：脚本复用生产 `retriever` 的 `rrf_fuse` / `restore_parents` 和 `rerank_documents`，rerank 候选数为 `FUSION_TOP_K=20`、每父块最多 2000 字（`RERANK_DOC_CHARS`）。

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

评测说明和消融原始输出见 [eval/README.md](eval/README.md)，冻结基线见 [docs/eval/v3_baseline.md](docs/eval/v3_baseline.md)。

结果解读与边界：

- 语料中制度、规范类关键词密度高，BM25 的 Page Recall@5 明显优于 dense；dense 的优势需要靠同义改写类问题体现。
- 按朴素等权 RRF 融合时指标低于单独 BM25，说明在这个小语料上融合权重需要校准；不能假设「混合一定更好」。
- reranker 将 Page Recall@5 从 RRF 的 0.514 提到 0.657、Page MRR 从 0.374 提到 0.610，但 CPU 单次增量 P95 约 27.4 秒，远高于 dense 的 0.14 秒，端到端延迟并不理想。
- **重要 caveat**：rrf / rerank 的 P95 是在预先算好的 dense 和 BM25 候选上测得的增量，不是端到端响应时间；File Recall@5 在单路和 RRF 上为 0.857、rerank 为 0.971，样本只有 40 题，不应把这组数字外推为大语料结论。
- 这一节只衡量检索层，不代表最终回答的事实正确率；答案层结果见下一节 RAGAS 评测。

## 答案层评测（RAGAS）

在同样的 40 题上接入 RAGAS 0.4.4：35 道可回答题用 RAGAS 四指标打分，5 道无答案题单独统计拒答率。裁判 LLM 为 `deepseek-chat`（temperature=0），裁判 Embedding 为本地 BGE-M3。2026-12-16 全量重跑使用 `--no-rerank`（8GB 内存机器上同时加载 BGE-M3 与 reranker 内存不足），生产 Docker 配置默认开启 rerank。

| 指标 | 均值 | 有效样本 |
|---|---:|---:|
| Faithfulness | 0.5991 | 35 |
| AnswerRelevancy | 0.5102 | 35 |
| ContextPrecisionWithReference | 0.5048 | 35 |
| ContextRecall | 0.5575 | 35 |

同时统计了可回答题的误拒答：**17/35（48.57%）**（判据为 trace 含 `no_answer` 节点，或回答包含拒答短语；本次 Faithfulness 有效样本为 35/35，较上次的 33/35 少了 2 个裁判输出超长样本）；无答案题正确拒答 5/5。这次低分主要不是「模型幻觉」，而是检索/文档评分没有把答案送进上下文：例如复旦汇编「第 3/11 项」没有命中目录页，Think Python 的列表/元组问题召回了安全题库页面，GB/T 45654 只命中封面和参考文献。注意 17/35 是偏严的启发式口径：q32 给出了带引用的实质回答，只因解释中出现“资料中未找到”被计入；其中 10 道实际走到 `no_answer` 节点。完整配置、逐题数据、低分案例和人工复核见 [docs/eval/v4_ragas.md](docs/eval/v4_ragas.md)；这组结果仍把「可回答题误拒答率」暴露为下一步最值得修的指标。

评测依赖单独放在 [requirements-eval.txt](requirements-eval.txt)，不进入 API 镜像和 CI；完整逐题回答缓存与 RAGAS 产物已在 `.gitignore` 中排除。

## 项目结构

```text
app/
  api.py            FastAPI /health、/chat，UTF-8 JSON 响应
  security.py       API Key 鉴权、滑动窗口限流与并发信号量
  graph.py          LangGraph 状态图：路由、改写、生成、评分、重试
  observability.py  请求 ID、JSON 日志、脱敏与节点 trace
  prompts.py        ROUTE / REWRITE / GRADE / GENERATE / DIRECT 提示词
  state.py          RAGState 与结构化的 RouteResult / GradeResult
  retriever.py      dense + BM25、RRF 融合、父块去重、rerank
  store.py          Qdrant 本地库与 BGE-M3 嵌入
  reranker.py       CrossEncoder 重排
  chunker.py        父子分块
  parent_store.py   父块 SQLite
  bm25_store.py     jieba + BM25
  checkpointer.py   SQLite checkpointer
  ingest_v2.py      PDF → 父子块 → Qdrant / SQLite / BM25
  index_health.py   索引健康检查与 manifest 读写
  sources.py        引用与上下文格式化
scripts/init_project.py   一键检查 .env/模型/PDF 并构建 storage 索引
tests/                      单元测试与 API 测试
eval/                       40 题数据集与消融脚本
  eval/run_ragas.py          RAGAS 答案层评测脚本（本地评测环境使用）
ui/
  gradio_app.py             Gradio 前端（薄 HTTP 客户端）
  api_client.py             调用 FastAPI 与中文错误映射
docs/eval/v3_baseline.md    冻结的 v3 检索与 API 基线
docs/eval/v4_ragas.md       RAGAS 答案层评测报告
data/README.md              需要自备的 5 篇 PDF 清单
.github/workflows/ci.yml    GitHub Actions CI
requirements-eval.txt       RAGAS 评测依赖（不进入 API 镜像/CI）
requirements-ui.txt         Gradio 前端依赖（不进入 API 镜像/CI）
Dockerfile / docker-compose.yml / DOCKER.md
```

`data/*.pdf`、`storage/`、`models/`、`.index_backup/`、`qdrant_db/`、`parent_store.sqlite3`、`bm25_corpus.jsonl`、`.env`、`eval/reports/`、`eval/ragas_samples.jsonl`、`eval/ragas_checkpoints.sqlite3`、`.venv/`、`.venv-eval/` 都已在 `.gitignore` 中排除。`storage/` 是唯一运行索引根目录；早期放在项目根目录的重复索引已备份到 `.index_backup/`，不参与运行。

## 设计取舍

- **Qdrant local 而非服务端**：本地文件模式不需要额外容器，适合单机演示和 Windows 开发；代价是只能单进程访问，也限制了多 worker 扩展。
- **父子块**：只把子块送进向量检索和 BM25，命中后再取父块给 LLM，减少「小片段缺上下文」的问题，同时避免直接检索大块导致语义被稀释。
- **路由用结构化输出**：LLM 返回 `{route, reason}`，解析失败或非法路由时自动回退到 `rag`，保证最坏情况下仍走原来的检索链路。
- **索引与健康检查**：只保留 `storage/` 一份索引，并用 `storage/index_manifest.json` 记录构建结果；`/health` 只做轻量文件/manifest 一致性检查，半成品索引会失败而不是静默放行，但不加载模型、不执行真实检索。
- **失败边界**：模型节点（route / rewrite / grade / direct_answer / generate）调用失败时按固定文案降级并写 `node_fallback` 结构化日志；检索或存储本身异常会向上抛出，由 API 返回 `500`，不把基础设施故障伪装成知识库无答案。
- **本地模型离线加载**：避免每次启动访问网络，也让 Docker 镜像可以保持 2.5GB 左右而不用把 4.5GB 模型打进去。
- **先做评测再做平台**：在只有 5 篇文档时优先把检索消融、失败回退和测试写清楚，而不是先堆 UI 或接入更大的框架。

## 已知限制与下一步

- Gradio 前端已完成本地演示（P1-C），但尚未加入 Docker Compose 的独立 UI service，也没有浏览器端自动化测试；当前 UI 不提供流式输出。
- 鉴权是项目级共享 API Key，不是多用户账号系统：`session_id` 由客户端自选、服务端不校验归属；checkpoint 无 TTL，会保存问题、回答与检索上下文；Gradio 前端无登录；本地演示默认无 TLS；RAG Prompt 尚未声明提示词注入专门防护。
- 服务不信任 `X-Forwarded-For`，限流按直连 TCP 客户端 IP 分桶；部署在反向代理后会共用代理 IP 的限流桶，需要区分客户端时应在可信代理层处理。
- 已接入 RAGAS 答案层评测（2026-12-16 重跑，`--no-rerank`），但当前可回答题误拒答仍偏高（自动判据 17/35，包含“实质回答但含资料不足说明”的边界样本）；下一步优先修检索/文档评分（跨文档召回、目录页、RRF 权重、跨语言查询），并在内存充足的机器上补跑带 rerank 的对照评测。
- `/health` 只校验本地 Qdrant / 父块 SQLite / BM25 / manifest 的存在性与数量一致性，不检查 LLM API 连通性、模型文件是否可加载或检索质量；Docker Compose 的 healthcheck 仍调用该接口。
- Qdrant local 是单实例单进程；如需并发或生产部署，迁移到 Qdrant Server 并重新评估并发与多 worker。
- 鉴权、限流和并发保护已在单进程内实现；由于 Qdrant local / SQLite 仍是单 worker，限流状态未跨进程共享，迁移 Qdrant Server 多 worker 时需改用 Redis 等共享存储。已有请求 ID、结构化日志与节点 trace，但还没有集中式指标/追踪后端（可接 LangSmith / Prometheus）。
- reranker 在 CPU 上较慢，可评估 GPU、ONNX 量化或更小的重排模型。
- 语料仅 5 篇、40 题，评测结论只适用于该小样本场景。

## 开发过程（v0 → v5）

| 版本 | 内容 |
|---|---|
| v0 | PyPDFLoader、RecursiveCharacterTextSplitter、BGE-M3、Qdrant、最小问答 |
| v1 | LangGraph 改造：查询改写、文档评分、条件重试、拒答 |
| v2 | 父子分块、BM25 + dense + RRF、bge-reranker、40 题消融评测 |
| v3 | FastAPI、SQLite checkpointer 多轮会话、Docker Compose，冻结基线 `v3.0` |
| v4 | 问题路由（rag / chat / meta）、pytest、CI、一键初始化、根 README |
| v5-p1 | 结构化可观测性（请求 ID、JSON 日志、node trace）、RAGAS 答案层评测、Gradio 前端（P1-C）、API Key 鉴权/限流/并发保护（P1-D） |

当前主分支为 `main`，基线标签为 `v3.0`。
