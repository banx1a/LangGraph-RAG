import json
import logging
from contextlib import contextmanager

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app import api, config, graph
from app.observability import JsonFormatter, normalize_request_id, redact

client = TestClient(api.app)


class CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []
        self.setFormatter(JsonFormatter())

    def emit(self, record):
        self.lines.append(self.format(record))


@contextmanager
def captured_logs():
    handler = CaptureHandler()
    logger = logging.getLogger("rag")
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)


def test_chat_returns_request_id_and_structured_log(monkeypatch):
    docs = [
        Document(
            page_content="实验室内严禁吸烟。",
            metadata={"source": "09_实验室安全手册.pdf", "page": 10, "category": "lab_safety"},
        )
    ]
    state = {
        "query": "实验室着火怎么办",
        "retry_count": 1,
        "route": "rag",
        "trace": [
            {"node": "route_question", "ms": 1.25},
            {"node": "rewrite", "ms": 2.5},
        ],
    }

    def fake_ask(question, thread_id="default"):
        return "先疏散并报警。", docs, state

    monkeypatch.setattr(api, "ask", fake_ask)
    with captured_logs() as logs:
        r = client.post(
            "/chat",
            headers={"X-Request-ID": "req-123"},
            json={"session_id": "s1", "question": "实验室着火怎么办"},
        )

    assert r.status_code == 200
    assert r.headers["X-Request-ID"] == "req-123"
    events = [json.loads(line) for line in logs.lines]
    chats = [event for event in events if event["event"] == "chat"]
    assert len(chats) == 1
    chat = chats[0]
    assert chat["request_id"] == "req-123"
    assert chat["session_id"] == "s1"
    assert chat["status"] == "ok"
    assert chat["route"] == "rag"
    assert chat["query"] == "实验室着火怎么办"
    assert chat["retry_count"] == 1
    assert chat["citations"] == 1
    assert chat["node_ms"] == state["trace"]
    assert "实验室内严禁吸烟。" not in "\n".join(logs.lines)


def test_health_generates_request_id():
    r = client.get("/health")
    assert r.status_code == 200
    request_id = r.headers.get("X-Request-ID")
    assert request_id
    assert len(request_id) == 32
    assert normalize_request_id(request_id) == request_id


def test_traced_appends_node_and_duration():
    def node(state):
        return {"answer": "ok"}

    wrapped = graph.traced("retrieve", node)
    out = wrapped({"trace": [{"node": "route_question", "ms": 0.5}]})

    assert out["answer"] == "ok"
    assert [item["node"] for item in out["trace"]] == ["route_question", "retrieve"]
    assert isinstance(out["trace"][-1]["ms"], (int, float))
    assert out["trace"][-1]["ms"] >= 0


class _FakeSnapshot:
    values = {"history": []}


class _FakeGraph:
    def __init__(self):
        self.initial_state = None
        self.updated = None

    def get_state(self, cfg):
        return _FakeSnapshot()

    def invoke(self, initial_state, config):
        self.initial_state = initial_state
        return {
            **initial_state,
            "answer": "ok",
            "trace": [{"node": "route_question", "ms": 1.0}],
        }

    def update_state(self, cfg, values):
        self.updated = values


def test_ask_initializes_trace(monkeypatch):
    fake = _FakeGraph()
    monkeypatch.setattr(graph, "build_graph", lambda: fake)

    answer, docs, state = graph.ask("你好", "t1")

    assert fake.initial_state["trace"] == []
    assert answer == "ok"
    assert docs == []
    assert state["trace"] == [{"node": "route_question", "ms": 1.0}]
    assert fake.updated["history"][0]["question"] == "你好"


def test_redact_handles_authorization_header_and_sk_keys():
    text = redact("Authorization: Bearer topsecret apikey=sk-1234567890abcdef")
    assert "topsecret" not in text
    assert "sk-1234567890abcdef" not in text
    assert "[REDACTED]" in text


def test_chat_error_hides_exception_and_redacts_logs(monkeypatch):
    secret = "sk-test-secret-1234567890"
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", secret)

    def broken_ask(question, thread_id="default"):
        raise RuntimeError(
            f"upstream failed Authorization: Bearer secret-token api_key={secret}"
        )

    monkeypatch.setattr(api, "ask", broken_ask)
    with captured_logs() as logs:
        r = client.post(
            "/chat",
            headers={"X-Request-ID": "req-error"},
            json={"session_id": "s-err", "question": "火"},
        )

    assert r.status_code == 500
    assert r.headers["X-Request-ID"] == "req-error"
    assert "req-error" in r.text
    assert "secret-token" not in r.text
    assert secret not in r.text
    text = "\n".join(logs.lines)
    assert secret not in text
    assert "secret-token" not in text
    events = [json.loads(line) for line in logs.lines]
    errors = [event for event in events if event["event"] == "chat_error"]
    assert len(errors) == 1
    error = errors[0]
    assert error["level"] == "ERROR"
    assert error["request_id"] == "req-error"
    assert error["error_type"] == "RuntimeError"
    assert error["status"] == "error"
    assert error["session_id"] == "s-err"
    assert "traceback" in error

