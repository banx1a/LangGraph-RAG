from pathlib import Path
import os

from dotenv import load_dotenv

# 项目根目录：Langgraph Rag/
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE, override=False)

# 数据与索引目录
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"

# LLM 配置：具体值由 .env 填，不在代码里写死 key
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "deepseek").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()

# v1 Agentic RAG
MAX_RETRIES = 2         # 最多改写两次，防止死循环
GRADE_DOC_CHARS = 800   # 评分时每个文档只提取前800字，控制prompt长度
MAX_HISTORY_TURNS = 3   # 每次prompt只带最近3次会话，避免上下文过长

# ===== v2：父子分块 + 混合检索 =====
COLLECTION_NAME_V2 = "rag_v2_parent_child_bge_m3"

PARENT_CHUNK_SIZE = 2000
PARENT_CHUNK_OVERLAP = 200
CHILD_CHUNK_SIZE = 500
CHILD_CHUNK_OVERLAP = 100

DENSE_TOP_K = 20
BM25_TOP_K = 20
RRF_K = 60
FUSION_TOP_K = 20
RERANK_TOP_K = 4


def _path_env(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default)))


def _positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} 必须是正整数，当前值：{raw!r}") from exc
    if value < 1:
        raise RuntimeError(f"{name} 必须是正整数，当前值：{raw!r}")
    return value


# 本地用 DENSE_MODEL / RERANK_MODEL；兼容 Docker Compose 的 *_PATH 变量。
DENSE_MODEL = (
    os.getenv("DENSE_MODEL", "").strip()
    or os.getenv("BGE_M3_MODEL_PATH", "").strip()
    or str(BASE_DIR / "models" / "bge-m3")
)
RERANK_MODEL = (
    os.getenv("RERANK_MODEL", "").strip()
    or os.getenv("RERANKER_PATH", "").strip()
    or str(BASE_DIR / "models" / "bge-reranker-v2-m3")
)
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

# storage/ 是本地与 Docker 共用的唯一索引根目录。
QDRANT_DIR = _path_env("QDRANT_DIR", STORAGE_DIR / "qdrant_db")
PARENT_DB = _path_env("PARENT_DB", STORAGE_DIR / "parent_store.sqlite3")
BM25_CORPUS = _path_env("BM25_CORPUS", STORAGE_DIR / "bm25_corpus.jsonl")
INDEX_MANIFEST = _path_env("INDEX_MANIFEST", STORAGE_DIR / "index_manifest.json")

CHECKPOINT_DB = _path_env(
    "CHECKPOINT_DB",
    BASE_DIR / "checkpoints" / "checkpoints.sqlite3",
)

RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() == "true"

API_AUTH_ENABLED = os.getenv("API_AUTH_ENABLED", "false").strip().lower() in {
    "1", "true", "yes", "on"
}

API_KEYS = tuple(
    key.strip()
    for key in os.getenv("API_KEYS", "").split(",")
    if key.strip()
)

RATE_LIMIT_PER_MINUTE = _positive_int_env("RATE_LIMIT_PER_MINUTE", 30)
# Qdrant local 与 SQLite checkpointer 仅支持单请求执行；仅接受 1
CHAT_MAX_CONCURRENCY = _positive_int_env("CHAT_MAX_CONCURRENCY", 1)
