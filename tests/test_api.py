from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app import api

client = TestClient(api.app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_chat(monkeypatch):
    def fake_ask(question, thread_id="default"):
        docs = [
            Document(
                page_content="实验室发生火灾应先疏散并报警。",
                metadata={
                    "source": "09_上海商学院实验室安全手册.pdf",
                    "page": 10,
                    "category": "lab_safety",
                },
            )
        ]
        state = {
            "query": "实验室火灾怎么处理",
            "retry_count": 1,
            "route": "rag",
        }
        return "先疏散并报警。", docs, state

    monkeypatch.setattr(api, "ask", fake_ask)
    r = client.post(
        "/chat",
        json={"session_id": "test", "question": "实验室火灾怎么处理"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["answer"] == "先疏散并报警。"
    assert data["route"] == "rag"
    assert data["citations"][0]["source"] == "09_上海商学院实验室安全手册.pdf"
    assert data["retry_count"] == 1


def test_chat_meta_returns_no_citations(monkeypatch):
    def fake_ask(question, thread_id="default"):
        state = {"query": question, "retry_count": 0, "route": "meta"}
        return "你刚才问的是实验室火灾处理。", [], state

    monkeypatch.setattr(api, "ask", fake_ask)
    r = client.post(
        "/chat",
        json={"session_id": "test-meta", "question": "我刚才问了什么？"},
    )

    assert r.status_code == 200
    data = r.json()
    assert data["route"] == "meta"
    assert data["citations"] == []
    assert "实验室火灾" in data["answer"]


def test_chat_rejects_empty_question():
    r = client.post(
        "/chat",
        json={"session_id": "test", "question": ""},
    )

    assert r.status_code == 422


def test_app_lifespan_closes_store(monkeypatch):
    called = []
    monkeypatch.setattr(api, "close_store", lambda: called.append(True))

    with TestClient(api.app) as test_client:
        assert test_client.get("/health").status_code == 200

    assert called == [True]
