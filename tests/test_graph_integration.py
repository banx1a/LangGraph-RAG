from types import SimpleNamespace
import logging

import pytest
from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver

from app import graph
from app.state import GradeResult, RouteResult


class FakeRouter:
    def __init__(self, route):
        self.route = route

    def invoke(self, messages):
        return RouteResult(route=self.route, reason="test")


class FakeGrader:
    def __init__(self, indices):
        self.indices = indices

    def invoke(self, messages):
        return GradeResult(relevant_indices=list(self.indices), reason="test")


class FakeLLM:
    def __init__(self, generate_error=None):
        self.generate_error = generate_error
        self.calls = []
        self.prompts = []

    def invoke(self, messages):
        system = messages[0].content
        self.prompts.append(messages)
        if "查询改写器" in system:
            self.calls.append("rewrite")
            return SimpleNamespace(content="rewritten query")
        if "知识库问答助手" in system:
            self.calls.append("generate")
            if self.generate_error is not None:
                raise self.generate_error
            return SimpleNamespace(content="基于资料的答案 [1]")
        if "对话助手" in system:
            self.calls.append("direct")
            return SimpleNamespace(content="直接回答")
        raise AssertionError(f"unexpected system prompt: {system}")


class FakeSearch:
    def __init__(self, docs):
        self.docs = docs
        self.calls = []

    def __call__(self, query, top_k=None):
        self.calls.append((query, top_k))
        return list(self.docs)


@pytest.fixture
def graph_env(monkeypatch):
    saver = InMemorySaver()
    monkeypatch.setattr(graph, "get_checkpointer", lambda: saver)
    graph.build_graph.cache_clear()
    yield saver
    graph.build_graph.cache_clear()


def _configure(monkeypatch, route, *, indices=None, docs=None, llm=None):
    router = FakeRouter(route)
    llm = llm or FakeLLM()
    search = FakeSearch(docs or [])
    grader = FakeGrader(indices or [])
    monkeypatch.setattr(graph, "get_router", lambda: router)
    monkeypatch.setattr(graph, "get_grader", lambda: grader)
    monkeypatch.setattr(graph, "get_llm", lambda: llm)
    monkeypatch.setattr(graph, "hybrid_search", search)
    graph.build_graph.cache_clear()
    return router, llm, search


def test_ask_persists_history_and_isolates_threads(monkeypatch, graph_env):
    _router, _llm, search = _configure(monkeypatch, "chat")

    answer1, docs1, state1 = graph.ask("你好", thread_id="t1")
    assert answer1 == "直接回答"
    assert docs1 == []
    assert state1["route"] == "chat"

    answer2, _docs2, _state2 = graph.ask("第二句", thread_id="t1")
    assert answer2 == "直接回答"
    assert search.calls == []

    compiled = graph.build_graph()
    values = compiled.get_state({"configurable": {"thread_id": "t1"}}).values
    assert values["history"] == [
        {"question": "你好", "answer": "直接回答"},
        {"question": "第二句", "answer": "直接回答"},
    ]
    other = compiled.get_state({"configurable": {"thread_id": "t2"}}).values
    assert other.get("history", []) == []


def test_meta_question_does_not_retrieve_and_sees_history(monkeypatch, graph_env):
    router, llm, search = _configure(monkeypatch, "chat")
    graph.ask("你好", thread_id="t1")

    router.route = "meta"
    answer, docs, state = graph.ask("我刚才问了什么？", thread_id="t1")

    assert answer == "直接回答"
    assert docs == []
    assert state["route"] == "meta"
    assert search.calls == []
    direct_prompts = [
        messages for messages in llm.prompts if "对话助手" in messages[0].content
    ]
    prompt_text = "\n".join(str(message.content) for message in direct_prompts[-1])
    assert "用户：你好" in prompt_text


def test_no_relevant_docs_retries_twice_then_refuses(monkeypatch, graph_env):
    doc = Document(
        page_content="candidate",
        metadata={"chunk_id": "c1", "source": "a.pdf", "page": 0, "category": "cat"},
    )
    _router, llm, search = _configure(monkeypatch, "rag", indices=[], docs=[doc])

    answer, _docs, state = graph.ask("查不到的问题", thread_id="t1")

    assert answer == graph.NO_DOCS_ANSWER
    assert len(search.calls) == 2
    assert state["retry_count"] == 2
    assert llm.calls.count("rewrite") == 2
    nodes = [item["node"] for item in state["trace"]]
    assert nodes.count("rewrite") == 2
    assert nodes.count("retrieve") == 2
    assert nodes.count("grade") == 2
    assert "no_answer" in nodes
    assert "generate" not in nodes


def test_generate_failure_degrades_and_logs(monkeypatch, graph_env):
    events = []
    monkeypatch.setattr(
        graph,
        "log_event",
        lambda event, **kwargs: events.append((event, kwargs)),
    )
    doc = Document(
        page_content="实验室发生火灾应先疏散。",
        metadata={"chunk_id": "c1", "source": "a.pdf", "page": 0, "category": "cat"},
    )
    llm = FakeLLM(generate_error=RuntimeError("llm down"))
    _router, _llm, _search = _configure(
        monkeypatch, "rag", indices=[1], docs=[doc], llm=llm
    )

    answer, _docs, state = graph.ask("实验室火灾怎么办", thread_id="t1")

    assert answer == graph.DIRECT_FALLBACK_ANSWER
    assert state["route"] == "rag"
    assert state["answer"] == graph.DIRECT_FALLBACK_ANSWER
    failures = [
        kwargs
        for event, kwargs in events
        if event == "node_fallback" and kwargs.get("node") == "generate"
    ]
    assert len(failures) == 1
    assert failures[0]["level"] == logging.WARNING
    assert failures[0]["error_type"] == "RuntimeError"
    assert "llm down" in failures[0]["reason"]


def test_retrieve_error_is_not_hidden(monkeypatch, graph_env):
    def broken_search(query, top_k=None):
        raise RuntimeError("index down")

    _router, _llm, _search = _configure(monkeypatch, "rag", llm=FakeLLM())
    monkeypatch.setattr(graph, "hybrid_search", broken_search)

    with pytest.raises(RuntimeError, match="index down"):
        graph.ask("实验室火灾怎么办", thread_id="t1")
