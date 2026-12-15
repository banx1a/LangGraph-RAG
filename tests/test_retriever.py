from langchain_core.documents import Document

from app import retriever


def _dense_doc(chunk_id: str, parent_id: str) -> Document:
    return Document(
        page_content=f"child-{chunk_id}",
        metadata={
            "chunk_id": chunk_id,
            "parent_id": parent_id,
            "source": "s.pdf",
            "page": 0,
            "category": "campus",
        },
    )


def _setup_hybrid(monkeypatch, rerank_enabled: bool = False):
    dense = [
        _dense_doc("a", "p1"),
        _dense_doc("b", "p2"),
    ]
    sparse = [
        {
            "chunk_id": "c",
            "parent_id": "p2",
            "source": "s.pdf",
            "page": 2,
            "category": "campus",
        },
        {
            "chunk_id": "d",
            "parent_id": "p3",
            "source": "s.pdf",
            "page": 3,
            "category": "campus",
        },
    ]
    parents = {
        "p1": {
            "parent_id": "p1",
            "source": "s.pdf",
            "page": 1,
            "category": "campus",
            "text": "parent one",
        },
        "p2": {
            "parent_id": "p2",
            "source": "s.pdf",
            "page": 2,
            "category": "campus",
            "text": "parent two",
        },
        "p3": {
            "parent_id": "p3",
            "source": "s.pdf",
            "page": 3,
            "category": "campus",
            "text": "parent three",
        },
    }

    monkeypatch.setattr(retriever, "_dense_search", lambda query, k: dense)
    monkeypatch.setattr(retriever, "bm25_search", lambda query, k: sparse)
    monkeypatch.setattr(retriever, "get_parent", lambda parent_id: parents.get(parent_id))
    monkeypatch.setattr(retriever.config, "RERANK_ENABLED", rerank_enabled)


def test_hybrid_search_expands_children_to_unique_parents(monkeypatch):
    _setup_hybrid(monkeypatch, rerank_enabled=False)

    docs = retriever.hybrid_search("火灾怎么处理", top_k=2)

    assert [doc.metadata["parent_id"] for doc in docs] == ["p1", "p2"]
    assert docs[0].page_content == "parent one"


def test_hybrid_search_sends_fused_parents_to_reranker(monkeypatch):
    _setup_hybrid(monkeypatch, rerank_enabled=True)
    captured = {}

    def fake_rerank(query, docs, top_k):
        captured["query"] = query
        captured["parent_ids"] = [doc.metadata["parent_id"] for doc in docs]
        captured["top_k"] = top_k
        return [docs[-1]]

    monkeypatch.setattr(retriever, "rerank_documents", fake_rerank)

    docs = retriever.hybrid_search("火灾怎么处理", top_k=1)

    assert [doc.metadata["parent_id"] for doc in docs] == ["p3"]
    assert captured == {
        "query": "火灾怎么处理",
        "parent_ids": ["p1", "p2", "p3"],
        "top_k": 1,
    }


def test_hybrid_search_falls_back_to_rrf_when_reranker_fails(monkeypatch):
    _setup_hybrid(monkeypatch, rerank_enabled=True)

    def broken_rerank(query, docs, top_k):
        raise RuntimeError("reranker unavailable")

    monkeypatch.setattr(retriever, "rerank_documents", broken_rerank)

    docs = retriever.hybrid_search("火灾怎么处理", top_k=2)

    assert [doc.metadata["parent_id"] for doc in docs] == ["p1", "p2"]
