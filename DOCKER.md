# Docker 部署说明

这份文档说明如何把已经能在本机运行的 FastAPI RAG 服务装进 Docker 镜像，
并通过 docker compose 启动；当前配置适用于 main 上的 v5（含鉴权/限流）。

## 1. 整体结构

~~~
浏览器 / PowerShell
        |
        | http://127.0.0.1:8000
        v
Windows 的 8000 端口
        |
        | Docker 端口映射
        v
容器 rag-api
  └─ uvicorn app.api:app --workers 1
       ├─ /health（公开，检查索引与 manifest，失败返回 503）
       └─ /chat -> 鉴权 -> 限流 -> 并发信号量
            └─ LangGraph: route_question
                 ├─ rag -> rewrite -> retrieve -> grade -> generate/no_answer
                 └─ chat / meta -> direct_answer
                 ├─ Qdrant 本地库      /app/storage/qdrant_db
                 ├─ 父块 SQLite        /app/storage/parent_store.sqlite3
                 ├─ BM25 语料          /app/storage/bm25_corpus.jsonl
                 ├─ 索引 manifest      /app/storage/index_manifest.json
                 ├─ LangGraph 会话      /app/storage/checkpoints/checkpoints.sqlite3
                 ├─ BGE-M3              /models/bge-m3（只读挂载）
                 └─ bge-reranker        /models/reranker（只读挂载）
~~~

关键点：

- 镜像里只有 **代码 + Python 依赖**。
- 模型、PDF、Qdrant 索引、SQLite 都不进镜像，运行时用 volume 挂载。
- 容器内监听 0.0.0.0:8000，宿主机通过 8000:8000 访问。
- Qdrant 本地模式是单进程文件锁，所以 --workers 1，不能开多 worker。
- `CHAT_MAX_CONCURRENCY` 当前仅支持 1：Qdrant local 与 SQLite checkpointer 只支持单进程单请求执行，其他值启动会报错。
- `docker-compose.yml` 通过 `env_file: .env` 注入 API 鉴权和限流配置；镜像内不包含 `.env`。

## 2. 新增/修改了哪些文件

| 文件 | 作用 |
|---|---|
| Dockerfile | 定义镜像：Python 3.11、CPU torch、依赖、启动命令 |
| .dockerignore | 把 .env、模型、索引、PDF 排除在构建上下文之外 |
| docker-compose.yml | 定义端口、volume、环境变量、健康检查、内存限制 |
| requirements.txt | 固定本机已验证的依赖版本，保证重建可复现 |
| storage/ | 容器运行时唯一的索引根目录与持久化会话目录（含 index_manifest.json） |
| DOCKER.md | 本说明 |

## 3. 为什么用 volume，而不是 COPY 进镜像

如果把 qdrant_db、PDF、BGE-M3、reranker 都 COPY 进镜像：

- 镜像会变成 10GB 以上，构建和传输都很慢；
- 每次改索引都要重新 build；
- .env 里的 API Key 会被烤进镜像层，有泄露风险。

所以采用：

- ./storage:/app/storage：唯一一份索引和会话数据持久化在宿主机（本地初始化与 Docker 共用同一目录）；
- .env 中的 `BGE_M3_MODEL_PATH` / `RERANKER_PATH` 指向宿主机模型目录，只读挂载到容器 `/models/...`；
- env_file: .env：运行时注入密钥，不写进镜像。

## 4. 第一次构建

在项目根目录：

~~~powershell
cd "<项目根目录>"
docker compose build
~~~

如果 pip 下载慢，可以改用国内 PyPI 镜像：

~~~powershell
$env:PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
docker compose build
~~~

torch 的 CPU 包默认从 https://download.pytorch.org/whl/cpu 下载；
如果这个地址慢，可以在 docker-compose.yml 的 build.args 里改
TORCH_INDEX_URL，或者提前用代理下载。

## 5. 启动

~~~powershell
docker compose up -d
docker compose ps
docker compose logs -f rag-api
~~~

看到类似：

~~~
Uvicorn running on http://0.0.0.0:8000
~~~

说明服务起来了。第一次请求会加载 BGE-M3 和 reranker，CPU 上会比较慢，
请耐心等待，不要以为卡死。

### 5.1 启用 API 鉴权（可选）

默认 `API_AUTH_ENABLED=false`，本地调试仍可直接请求。要开启鉴权，在项目根 `.env` 增加：

~~~dotenv
API_AUTH_ENABLED=true
API_KEYS=key-one,key-two
RATE_LIMIT_PER_MINUTE=30
CHAT_MAX_CONCURRENCY=1
~~~

`API_KEYS` 用英文逗号分隔，至少填一个；留空时服务启动会直接报错。
修改 `.env` 后需要重建容器让新环境变量生效：

~~~powershell
docker compose up -d --force-recreate
~~~

如果同时启动 Gradio 前端，把任一 Key 填到 `RAG_API_KEY` 即可；UI 只在服务端读取它。

## 6. 验证

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/health
~~~

返回的 `checks` 应全部为 `true`（`qdrant` / `parent_db` / `bm25` / `manifest`）；索引缺失或与 manifest 不一致时返回 `503` 且 `status` 为 `unavailable`。compose 的 healthcheck 仍调用该接口。

或浏览器打开：

~~~
http://127.0.0.1:8000/docs
~~~

在 Swagger 里点 POST /chat -> Try it out，输入：

~~~json
{
  "session_id": "docker-test",
  "question": "实验室发生火灾应该怎么处理？"
}
~~~

也可以用 PowerShell：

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

启用鉴权后，请求需要额外带 `X-API-Key`：

~~~powershell
$headers = @{ "X-API-Key" = $env:RAG_API_KEY }
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/chat" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Headers $headers `
  -Body $body
~~~

`/health` 始终公开并检查索引。缺失或错误 Key 返回 `401`（频繁失败会按客户端 IP 在独立的 `auth-fail` 桶内预限流，超限返回 `429`）；超过 `RATE_LIMIT_PER_MINUTE` 返回 `429`；
并发槽位已满返回 `503`，并带 `Retry-After`，且不扣限流配额。可以用下面的命令确认鉴权已生效：

~~~powershell
# 不带 Key 应为 401
curl.exe -i -X POST "http://127.0.0.1:8000/chat" `
  -H "Content-Type: application/json; charset=utf-8" `
  -d '{"session_id":"auth-test","question":"你好"}'
~~~

> Windows PowerShell 5.1 默认按 Latin-1 发送字符串请求体，中文会变成 `?`。
> 上面的 `charset=utf-8` 不能省；或者直接用 Swagger / `curl.exe`。

多轮测试：同一个 session_id 连续问两个相关的问题，第二个问题应该能利用
LangGraph checkpoint 里的历史。

## 7. 常用命令

~~~powershell
# 看状态
docker compose ps

# 看日志
docker compose logs -f rag-api

# 重启
docker compose restart

# 停止但保留容器
docker compose stop

# 停止并删除容器/网络（storage 里的数据还在）
docker compose down

# 重新构建（改了代码或 requirements 后）
docker compose up -d --build

# 进入容器排查
docker compose exec rag-api sh
~~~

## 8. 常见问题

### 8.1 端口被占用

如果本机已经有一个 uvicorn 占用 8000：

~~~powershell
Get-NetTCPConnection -LocalPort 8000
~~~

先停掉本机服务，或者把 docker-compose.yml 改成 "8001:8000"，
然后访问 http://127.0.0.1:8001。

### 8.2 模型路径不存在

确认 `.env` 中这两个宿主机路径存在：

- `BGE_M3_MODEL_PATH`（例如 D:/models/bge-m3）
- `RERANKER_PATH`（例如 D:/models/bge-reranker-v2-m3）

如果模型在别处，修改 `.env` 里的这两个变量，不要直接改 docker-compose.yml。

### 8.3 Qdrant 报 lock / 无法打开

原因通常是宿主机和容器同时打开了同一个 qdrant_db。
Qdrant 本地模式只允许一个进程。解决：

- 停掉本机的 uvicorn / PyCharm 运行；
- 只让容器访问 storage/qdrant_db；
- 不要同时 docker compose up 和本机 uvicorn。

### 8.4 内存不足

BGE-M3 + reranker 在 CPU 上大约需要 4–6GB。Docker Desktop 默认可能只有
2GB，需要在 Docker Desktop -> Settings -> Resources 把 Memory 调到 8GB，
然后 Apply & restart。

### 8.5 第一次请求很慢

正常。模型加载 + CPU 推理需要几十秒。可以看日志确认它在加载，而不是崩溃。

### 8.6 改了代码但容器没变化

镜像里的代码是构建时 COPY 进去的，改完要重新 build：

~~~powershell
docker compose up -d --build
~~~

### 8.7 启用鉴权后一直 401，或服务起不来

- 确认请求头名字是 `X-API-Key`，值在 `.env` 的 `API_KEYS` 中；
- 确认改完 `.env` 后执行过 `docker compose up -d --force-recreate`；
- 如果日志里出现安全配置错误，检查 `API_AUTH_ENABLED=true` 时 `API_KEYS` 是否为空；
- 用 `docker compose logs rag-api` 查看启动日志，日志不会打印原始 Key。

## 9. 安全提醒

- .env 不要提交到 GitHub；.dockerignore 已经排除它。
- 如果 API Key 曾经出现在公开仓库/截图里，去 DeepSeek 控制台轮换。
- `API_KEYS` 和 `RAG_API_KEY` 也属于密钥，`.env.example` 只保留占位值；不要把真实 Key 写进 README、截图或提交记录。
- 限流桶和并发信号量保存在单进程内存中（限流器最多保留 4096 个桶，空桶自动清理）；当前 Qdrant local / SQLite 约束下仍使用 `--workers 1`，多 worker 需要额外的共享限流存储。
- 这是本地学习项目，容器以 root 运行；生产环境应使用非 root 用户、
  反向代理、HTTPS、密钥管理服务。
