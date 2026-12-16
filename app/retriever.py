import logging

from langchain_core.documents import Document

from app import config
from app.bm25_store import bm25_search
from app.observability import log_event, redact
from app.parent_store import get_parent
from app.reranker import rerank_documents
from app.store import get_store_v2


def _dense_search(query: str, k: int):
    return get_store_v2().similarity_search(query, k=k)


def _item_metadata(item):
    if isinstance(item, Document):
        return item.metadata
    return {
        "chunk_id": item.get("chunk_id"),
        "parent_id": item.get("parent_id"),
        "source": item.get("source"),
        "page": item.get("page"),
        "category": item.get("category"),
    }


def rrf_fuse(dense_items, sparse_rows, k: int = 60):
    """按 RRF 融合 dense 与 BM25 候选，返回去重后的 metadata 列表。"""
    scores = {}
    payload = {}

    for rank, item in enumerate(dense_items):
        meta = _item_metadata(item)
        chunk_id = meta.get("chunk_id")
        if not chunk_id:
            continue
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
        payload[chunk_id] = meta

    for rank, row in enumerate(sparse_rows):
        chunk_id = row.get("chunk_id")
        if not chunk_id:
            continue
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
        payload.setdefault(chunk_id, _item_metadata(row))

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [payload[chunk_id] for chunk_id, _ in ranked]


def restore_parents(metas, limit: int):
    """按 parent_id 去重还原父块，最多返回 limit 个。"""
    parents = []
    seen_parents = set()

    for meta in metas:
        if len(parents) >= limit:
            break
        parent_id = meta.get("parent_id")
        if not parent_id or parent_id in seen_parents:
            continue
        seen_parents.add(parent_id)
        parent = get_parent(parent_id)
        if not parent:
            continue
        parents.append(
            Document(
                page_content=parent["text"],
                metadata={
                    "parent_id": parent_id,
                    "source": parent["source"],
                    "page": parent["page"],
                    "category": parent["category"],
                },
            )
        )

    return parents


def hybrid_search(query: str, top_k: int = None):
    if top_k is None:
        top_k = config.RERANK_TOP_K

    dense_docs = _dense_search(query, config.DENSE_TOP_K)
    sparse_rows = bm25_search(query, config.BM25_TOP_K)

    fused = rrf_fuse(dense_docs, sparse_rows, config.RRF_K)
    parents = restore_parents(
        fused[: config.FUSION_TOP_K],
        config.FUSION_TOP_K,
    )

    if config.RERANK_ENABLED and parents:
        try:
            return rerank_documents(query, parents, top_k)
        except Exception as exc:
            log_event(
                "rerank_fallback",
                level=logging.WARNING,
                error_type=type(exc).__name__,
                reason=redact(str(exc)),
            )

    return parents[:top_k]
