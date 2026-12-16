# Docker 部署

当前 compose 配置使用 `langgraph-rag:v5` 镜像和 `langgraph-rag-v5` 容器（服务名 `rag-api`）。镜像只包含代码和依赖；模型、PDF 和索引通过 volume 挂载，运行配置从 `.env` 注入。

## 运行结构

~~~text
浏览器 / Swagger / PowerShell
        |
        | http://127.0.0.1:8000
        v
容器 rag-api（uvicorn --workers 1，监听 8000）
  ├─ GET /health   公开；检查 storage 索引和 manifest，失败返回 503
  ├─ POST /chat    鉴权 → 限流 → 并发槽 → LangGraph
  ├─ /app/storage  ./storage（可写）：Qdrant、父块 SQLite、BM25、manifest、checkpoint
  ├─ /app/data     ./data（只读）：原始 PDF
  ├─ /models/bge-m3     ${BGE_M3_MODEL_PATH}（只读）
  └─ /models/reranker   ${RERANKER_PATH}（只读）
~~~

- `route_question` 根据问题走两条分支：`rag` 进入 `rewrite → retrieve → grade → generate / no_answer`，`chat` / `meta` 直接 `direct_answer`。
- 容器内监听 `0.0.0.0:8000`，宿主机通过 `8000:8000` 访问。
- Qdrant local 和 SQLite 都是单进程模式，必须 `--workers 1`；`CHAT_MAX_CONCURRENCY` 只接受 1，其他值启动时报错。
- compose 通过 `env_file: .env` 注入配置和密钥，镜像内不包含 `.env`。
- `storage/` 是本地与容器共用的唯一索引根目录，使用前先在宿主机完成初始化（见 [README.md](README.md)）。

## 文件

| 文件 | 作用 |
|---|---|
| `Dockerfile` | `python:3.11-slim`、CPU 版 torch、依赖和启动命令 |
| `docker-compose.yml` | 端口、volume、环境变量、healthcheck、内存限制 |
| `.dockerignore` | 排除 `.env`、模型、索引、PDF 等 |
| `requirements.txt` | 固定依赖版本 |
| `storage/` | 索引、manifest 和会话数据（不入库） |

不把模型和索引 COPY 进镜像：模型与索引体积大，索引会频繁重建，把 `.env` 打进去还会泄露密钥。因此模型只读挂载，`storage/` 可写挂载，密钥在运行时注入。

## 构建

在项目根目录执行：

~~~powershell
docker compose build
~~~

pip 或 PyTorch 源下载慢时，修改 `docker-compose.yml` 中 `build.args` 下的 `PIP_INDEX_URL` / `TORCH_INDEX_URL`，再重新执行 `docker compose build`。

## 启动

~~~powershell
docker compose up -d
docker compose ps
docker compose logs -f rag-api
~~~

看到 `Uvicorn running on http://0.0.0.0:8000` 说明服务已启动。首次 `/chat` 需要把 BGE-M3 和 reranker 加载进内存，CPU 上约 20–25 秒，之后会复用模型。

修改 `.env` 后执行下面的命令让新配置生效，不需要重新 build：

~~~powershell
docker compose up -d --force-recreate
~~~

修改代码、依赖或 Dockerfile 后才需要 `docker compose up -d --build`。如果同时启动 Gradio 前端，在 `.env` 里填 `RAG_API_KEY`（取 `API_KEYS` 中的一个），UI 只在服务端读取它。

### 开启 API 鉴权

默认 `API_AUTH_ENABLED=false`。需要鉴权时在 `.env` 中配置：

~~~dotenv
API_AUTH_ENABLED=true
API_KEYS=key-one,key-two
RATE_LIMIT_PER_MINUTE=30
CHAT_MAX_CONCURRENCY=1
~~~

`API_KEYS` 用英文逗号分隔，至少填一个；开启鉴权但留空时服务会直接启动失败。改完后用 `docker compose up -d --force-recreate` 重建容器。

## 验证

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/health
~~~

返回的 `checks` 四项（`qdrant` / `parent_db` / `bm25` / `manifest`）应全部为 `true`；索引缺失或与 manifest 不一致时返回 `503`，`status` 为 `unavailable`。compose 的 healthcheck 调用这个接口。

也可以打开 <http://127.0.0.1:8000/docs>，在 Swagger 里调用 `POST /chat`，请求体示例：

~~~json
{
  "session_id": "docker-test",
  "question": "实验室发生火灾应该怎么处理？"
}
~~~

PowerShell 调用（Windows PowerShell 5.1 发中文需要显式指定 UTF-8）：

~~~powershell
$body = @{
  session_id = "docker-test"
  question = "实验室发生火灾应该怎么处理？"
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/chat" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body $body
~~~

开启鉴权后加请求头：

~~~powershell
$headers = @{ "X-API-Key" = $env:RAG_API_KEY }
# 在 Invoke-RestMethod 中加上 -Headers $headers
~~~

`/health` 始终公开；没有携带 Key 或 Key 错误的 `/chat` 请求返回 `401`，频繁失败会在按客户端 IP 的 `auth-fail` 桶内被限流为 `429`。超过 `RATE_LIMIT_PER_MINUTE` 返回 `429`；并发槽位已满返回 `503` 和 `Retry-After`，且不扣本次限流配额。可以不带 Key 请求一次确认鉴权已生效：

~~~powershell
curl.exe -i -X POST "http://127.0.0.1:8000/chat" `
  -H "Content-Type: application/json" `
  -d '{"session_id":"auth-test","question":"hi"}'
~~~

同一个 `session_id` 连续提问会复用 SQLite checkpoint 中的历史和会话状态。

## 常用命令

~~~powershell
docker compose ps                 # 状态
docker compose logs -f rag-api    # 日志
docker compose restart            # 重启
docker compose stop               # 停止，保留容器
docker compose down               # 删除容器和网络，保留 storage/
docker compose up -d --build      # 改代码或依赖后重建
docker compose exec rag-api sh    # 进入容器
~~~

## 常见问题

### 端口 8000 被占用

~~~powershell
Get-NetTCPConnection -LocalPort 8000
~~~

先停掉占用 8000 的本机服务；或者把 `docker-compose.yml` 的端口改成 `"8001:8000"`，然后访问 http://127.0.0.1:8001。

### 模型路径不存在

确认 `.env` 中的 `BGE_M3_MODEL_PATH` 和 `RERANKER_PATH` 指向实际模型目录。例如模型放在项目内 `models/` 时：

~~~dotenv
BGE_M3_MODEL_PATH=./models/bge-m3
RERANKER_PATH=./models/bge-reranker-v2-m3
~~~

这两个路径是相对 compose 文件所在目录解析的。模型位置变了就改 `.env`，不需要改 `docker-compose.yml`。

### Qdrant 报 lock 或无法打开

通常是宿主机和容器同时打开了同一个 `qdrant_db`。Qdrant local 只允许一个进程访问：

- 停掉本机的 uvicorn / PyCharm 运行；
- 只让容器访问 `storage/qdrant_db`；
- 不要同时执行 `docker compose up` 和本机 uvicorn。

### 内存不足

BGE-M3 + reranker 在 CPU 上大约需要 4–6GB。Docker Desktop 内存可能默认只有 2GB，需要在 Settings → Resources 调到 8GB 左右并重启；compose 里设置了 `mem_limit: 7g`。内存更小时，把 `docker-compose.yml` 中 `rag-api` 的 `RERANK_ENABLED` 改为 `"false"`，检索会退化为 RRF。

### 第一次请求很慢

模型加载和 CPU 推理需要几十秒，可以看日志确认它是在加载，而不是已经崩溃。

### 改了代码但容器没变化

镜像里的代码是构建时 COPY 进去的，改完要重新 build：

~~~powershell
docker compose up -d --build
~~~

### 启用鉴权后一直 401，或服务起不来

- 确认请求头名字是 `X-API-Key`，值在 `.env` 的 `API_KEYS` 中；
- 确认改完 `.env` 后执行过 `docker compose up -d --force-recreate`；
- 开启鉴权时 `API_KEYS` 不能为空；如果日志里出现安全配置错误，先检查这一项；
- 用 `docker compose logs rag-api` 查看启动日志，日志不会打印原始 Key。

## 安全提醒

- `.env` 不要提交到 GitHub，`.dockerignore` 已经排除它；`API_KEYS` 和 `RAG_API_KEY` 也都是密钥，文档和示例中只保留占位值。
- 如果 API Key 曾经出现在公开仓库、截图或日志里，去对应控制台轮换。
- 限流桶和并发信号量保存在单进程内存中（最多 4096 个桶，空桶自动清理）；当前 Qdrant local / SQLite 约束下仍使用 `--workers 1`，多 worker 需要额外的共享限流存储。
- 容器以 root 运行，这是本地学习项目；生产环境应使用非 root 用户、反向代理、HTTPS 和密钥管理服务。
