from functools import lru_cache

from sentence_transformers import CrossEncoder

from app import config

RERANK_DOC_CHARS = 2000


@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(
        config.RERANK_MODEL,
        device=config.EMBEDDING_DEVICE,
    )


def rerank_documents(query: str, docs, top_k: int):
    if not docs:
        return []

    pairs = [
        (query, doc.page_content[:RERANK_DOC_CHARS])
        for doc in docs
    ]
    scores = get_reranker().predict(pairs)

    ranked = sorted(
        zip(scores, docs),
        key=lambda x: x[0],
        reverse=True,
    )
    return [doc for _, doc in ranked[:top_k]]