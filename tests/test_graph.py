from langchain_core.documents import Document

from app import config, graph
from app.state import GradeResult


def test_format_history_keeps_only_recent_turns(monkeypatch):
    monkeypatch.setattr(config, "MAX_HISTORY_TURNS", 2)
    history = [
        {"question": "q1", "answer": "a1"},
        {"question": "q2", "answer": "a2"},
        {"question": "q3", "answer": "a3"},
    ]

    text = graph._format_history(history)

    assert "q1" not in text
    assert "q2" in text and "a2" in text
    assert "q3" in text and "a3" in text
    assert graph._format_history([]) == "（无）"


def test_route_after_grade_handles_relevant_empty_and_retry():
    assert (
        graph.route_after_grade(
            {"relevant_docs": [Document(page_content="x")]}
        )
        == "generate"
    )
    assert (
        graph.route_after_grade(
            {"relevant_docs": [], "retry_count": 1, "max_retries": 2}
        )
        == "rewrite"
    )
    assert (
        graph.route_after_grade(
            {"relevant_docs": [], "retry_count": 2, "max_retries": 2}
        )
        == "no_answer"
    )


class FakeGrader:
    def invoke(self, messages):
        return GradeResult(
            relevant_indices=[2, 2, 99, 0],
            reason="only the second document is relevant",
        )


def test_grade_documents_filters_and_validates_indices(monkeypatch):
    docs = [Document(page_content="a"), Document(page_content="b")]
    monkeypatch.setattr(graph, "get_grader", lambda: FakeGrader())

    out = graph.grade_documents({"question": "q", "docs": docs})

    assert out["relevant_docs"] == [docs[1]]
    assert out["grade_reason"] == "only the second document is relevant"


class BrokenGrader:
    def invoke(self, messages):
        raise RuntimeError("grader down")


def test_grade_documents_falls_back_to_all_docs(monkeypatch):
    docs = [Document(page_content="a"), Document(page_content="b")]
    monkeypatch.setattr(graph, "get_grader", lambda: BrokenGrader())

    out = graph.grade_documents({"question": "q", "docs": docs})

    assert out["relevant_docs"] == docs
    assert "grade failed" in out["grade_reason"]


def test_grade_documents_skips_llm_when_no_docs(monkeypatch):
    def unexpected_grader():
        raise AssertionError("没有候选文档时不应调用评分器")

    monkeypatch.setattr(graph, "get_grader", unexpected_grader)

    out = graph.grade_documents({"question": "q", "docs": []})

    assert out["relevant_docs"] == []
    assert out["grade_reason"] == "no retrieved docs"
