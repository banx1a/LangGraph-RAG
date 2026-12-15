from app import bm25_store


def test_tokenize_lowercases_and_drops_blank_tokens():
    tokens = bm25_store._tokenize("  RAG 实验室  ")

    assert "rag" in tokens
    assert "实验室" in tokens
    assert all(token == token.lower() and token.strip() for token in tokens)


def test_bm25_search_returns_positive_scores_in_order(monkeypatch):
    rows = [
        {"chunk_id": "a"},
        {"chunk_id": "b"},
        {"chunk_id": "c"},
        {"chunk_id": "d"},
    ]

    class FakeBM25:
        def get_scores(self, tokens):
            assert tokens
            return [0.0, 2.0, 1.0, 0.5]

    monkeypatch.setattr(bm25_store, "_load_bm25", lambda: (FakeBM25(), rows))

    results = bm25_store.bm25_search("实验室火灾", k=2)

    assert [row["chunk_id"] for row in results] == ["b", "c"]


def test_bm25_search_empty_query(monkeypatch):
    class ExplodingBM25:
        def get_scores(self, tokens):
            raise AssertionError("空查询不应计算 BM25")

    monkeypatch.setattr(
        bm25_store,
        "_load_bm25",
        lambda: (ExplodingBM25(), [{"chunk_id": "a"}]),
    )

    assert bm25_store.bm25_search("   ") == []
