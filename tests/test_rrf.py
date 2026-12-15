from langchain_core.documents import Document

from app import retriever


def _dense_doc(chunk_id: str, parent_id: str) -> Document:
    return Document(
        page_content=f"dense-{chunk_id}",
        metadata={
            "chunk_id": chunk_id,
            "parent_id": parent_id,
            "source": "s.pdf",
            "page": 0,
        },
    )


def test_rrf_merges_rankings_and_prefers_dense_payload():
    dense = [_dense_doc("a", "p1"), _dense_doc("b", "p2")]
    sparse = [
        {"chunk_id": "b", "parent_id": "p2"},
        {"chunk_id": "c", "parent_id": "p3"},
    ]

    ranked, payload = retriever._rrf(dense, sparse, k=60)

    assert [chunk_id for chunk_id, _ in ranked] == ["b", "a", "c"]
    assert ranked[0][1] > ranked[1][1] > ranked[2][1]
    assert payload["a"] is dense[0]
    assert payload["b"] is dense[1]
    assert payload["c"]["parent_id"] == "p3"


def test_rrf_ignores_rows_without_chunk_id():
    dense = [_dense_doc("a", "p1")]
    sparse = [{}, {"chunk_id": "b"}]

    ranked, payload = retriever._rrf(dense, sparse, k=60)

    assert [chunk_id for chunk_id, _ in ranked] == ["a", "b"]
    assert "chunk_id" in payload["b"]
