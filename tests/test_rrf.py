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


def test_rrf_merges_rankings_and_prefers_dense_metadata():
    dense = [_dense_doc("a", "p1"), _dense_doc("b", "p2")]
    sparse = [
        {"chunk_id": "b", "parent_id": "p2", "source": "sparse.pdf"},
        {"chunk_id": "c", "parent_id": "p3", "source": "s.pdf"},
    ]

    fused = retriever.rrf_fuse(dense, sparse, k=60)

    assert [meta["chunk_id"] for meta in fused] == ["b", "a", "c"]
    assert fused[0]["source"] == "s.pdf"
    assert fused[2]["parent_id"] == "p3"


def test_rrf_ignores_rows_without_chunk_id():
    dense = [_dense_doc("a", "p1")]
    sparse = [{}, {"chunk_id": "b"}]

    fused = retriever.rrf_fuse(dense, sparse, k=60)

    assert [meta["chunk_id"] for meta in fused] == ["a", "b"]
    assert fused[1]["parent_id"] is None
