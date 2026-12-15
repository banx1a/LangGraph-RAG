from langchain_core.documents import Document

from app import config
from app.bm25_store import bm25_search
from app.parent_store import get_parent
from app.store import get_store_v2
from app.reranker import rerank_documents

def _dense_search(query: str, k: int):
    return get_store_v2().similarity_search(query, k=k)


def _rrf(dense_docs, sparse_rows, k: int = 60):
    scores = {}
    payload = {}

    for rank, doc in enumerate(dense_docs):
        chunk_id = doc.metadata.get("chunk_id")
        if not chunk_id:
            continue
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
        payload[chunk_id] = doc

    for rank, row in enumerate(sparse_rows):
        chunk_id = row.get("chunk_id")
        if not chunk_id:
            continue
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
        payload.setdefault(chunk_id, row)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked, payload


def _row_meta(row):
    return {
        "chunk_id": row.get("chunk_id"),
        "parent_id": row.get("parent_id"),
        "source": row.get("source"),
        "page": row.get("page"),
        "category": row.get("category"),
    }


def hybrid_search(query: str, top_k: int = None):
    if top_k is None:
        top_k = config.RERANK_TOP_K

    dense_docs = _dense_search(query, config.DENSE_TOP_K)
    sparse_rows = bm25_search(query, config.BM25_TOP_K)

    ranked, payload = _rrf(
        dense_docs,
        sparse_rows,
        config.RRF_K,
    )

    parents = []
    seen_parents = set()

    for chunk_id, _ in ranked[: config.FUSION_TOP_K]:
        item = payload.get(chunk_id)
        if item is None:
            continue

        if isinstance(item, Document):
            meta = item.metadata
        else:
            meta = _row_meta(item)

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

    if config.RERANK_ENABLED and parents:
        try:
            return rerank_documents(query, parents, top_k)
        except Exception as exc:
            print(f"[rerank] 失败，回退到 RRF 结果：{exc}")

    return parents[:top_k]