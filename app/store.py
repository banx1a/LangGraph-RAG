from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app import config


@lru_cache(maxsize=1)
def get_embeddings():
    """
    加载本地 BGE-M3。
    不访问 HuggingFace，直接使用 D 盘上的模型目录。
    """
    return HuggingFaceEmbeddings(
        model_name=config.DENSE_MODEL,
        model_kwargs={"device": config.EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_client():
    """Qdrant 本地文件模式，不需要 Docker。"""
    return QdrantClient(path=str(config.QDRANT_DIR))


@lru_cache(maxsize=1)
def get_store():
    return QdrantVectorStore(
        client=get_client(),
        collection_name=config.COLLECTION_NAME,
        embedding=get_embeddings(),
    )


def close_store():
    """显式关闭 Qdrant 本地 client，避免解释器退出时的析构报错。"""
    try:
        if get_client.cache_info().currsize:
            get_client().close()
    except Exception:
        pass
    finally:
        get_store.cache_clear()
        get_store_v2.cache_clear()
        get_client.cache_clear()

@lru_cache(maxsize=1)
def get_store_v2():
    return QdrantVectorStore(
        client=get_client(),
        collection_name=config.COLLECTION_NAME_V2,
        embedding=get_embeddings(),
    )