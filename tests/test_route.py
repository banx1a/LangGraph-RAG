from app import graph
from app.state import RouteResult


class FakeRouter:
    def invoke(self, messages):
        return RouteResult(route="meta", reason="asks about history")


def test_route_question_meta(monkeypatch):
    monkeypatch.setattr(graph, "get_router", lambda: FakeRouter())
    out = graph.route_question(
        {
            "question": "我刚才问了什么",
            "history": [{"question": "火灾怎么办", "answer": "先疏散"}],
        }
    )
    assert out["route"] == "meta"


class BrokenRouter:
    def invoke(self, messages):
        raise RuntimeError("boom")


def test_route_question_fallback(monkeypatch):
    monkeypatch.setattr(graph, "get_router", lambda: BrokenRouter())
    out = graph.route_question({"question": "x", "history": []})
    assert out["route"] == "rag"


def test_route_after_question():
    assert graph.route_after_question({"route": "rag"}) == "rewrite"
    assert graph.route_after_question({"route": "chat"}) == "direct_answer"
    assert graph.route_after_question({"route": "meta"}) == "direct_answer"
