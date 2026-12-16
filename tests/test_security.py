import json
import logging
import threading
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app import api, config, security
from app.observability import JsonFormatter, redact

SECRET = "test-api-key-0123456789abcdef"
OTHER = "test-api-key-fedcba9876543210"


def _fake_ask(question, thread_id="default"):
    return "ok", [], {"query": question, "retry_count": 0, "route": "chat"}


def _enable_auth(monkeypatch, keys=(SECRET,)):
    monkeypatch.setattr(config, "API_AUTH_ENABLED", True)
    monkeypatch.setattr(config, "API_KEYS", tuple(keys))


def _healthy_index(monkeypatch):
    checks = {"qdrant": True, "parent_db": True, "bm25": True, "manifest": True}
    monkeypatch.setattr(api, "check_index", lambda **kwargs: checks)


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


def test_auth_disabled_allows_request_without_key(monkeypatch):
    monkeypatch.setattr(api, "ask", _fake_ask)
    r = TestClient(api.app).post(
        "/chat",
        json={"session_id": "s1", "question": "你好"},
    )
    assert r.status_code == 200


def test_auth_enabled_requires_valid_key_before_ask(monkeypatch):
    calls = []

    def fake_ask(question, thread_id="default"):
        calls.append(question)
        return "ok", [], {"query": question, "retry_count": 0, "route": "chat"}

    _enable_auth(monkeypatch)
    monkeypatch.setattr(api, "ask", fake_ask)
    client = TestClient(api.app)
    payload = {"session_id": "s1", "question": "你好"}

    missing = client.post("/chat", json=payload)
    assert missing.status_code == 401
    assert missing.json()["detail"] == "API Key 缺失或无效"
    assert missing.headers.get("www-authenticate") == "ApiKey"
    assert missing.headers.get("x-request-id")

    invalid = client.post(
        "/chat",
        json=payload,
        headers={"X-API-Key": "not-a-valid-key"},
    )
    assert invalid.status_code == 401
    assert invalid.json()["detail"] == "API Key 缺失或无效"
    assert calls == []

    ok = client.post(
        "/chat",
        json=payload,
        headers={"X-API-Key": SECRET},
    )
    assert ok.status_code == 200
    assert calls == ["你好"]


def test_auth_accepts_any_configured_key(monkeypatch):
    _enable_auth(monkeypatch, keys=(SECRET, OTHER))
    monkeypatch.setattr(api, "ask", _fake_ask)
    r = TestClient(api.app).post(
        "/chat",
        json={"session_id": "s1", "question": "你好"},
        headers={"X-API-Key": OTHER},
    )
    assert r.status_code == 200


def test_health_is_public_and_openapi_documents_api_key(monkeypatch):
    _enable_auth(monkeypatch)
    _healthy_index(monkeypatch)
    client = TestClient(api.app)

    assert client.get("/health").status_code == 200

    spec = client.get("/openapi.json").json()
    scheme = spec["components"]["securitySchemes"]["ApiKey"]
    assert scheme["type"] == "apiKey"
    assert scheme["in"] == "header"
    assert scheme["name"] == "X-API-Key"
    assert {"ApiKey": []} in spec["paths"]["/chat"]["post"]["security"]


def test_auth_enabled_without_keys_fails_closed(monkeypatch):
    monkeypatch.setattr(config, "API_AUTH_ENABLED", True)
    monkeypatch.setattr(config, "API_KEYS", ())

    with pytest.raises(RuntimeError):
        security.validate_security_config()

    r = TestClient(api.app).post(
        "/chat",
        json={"session_id": "s1", "question": "你好"},
        headers={"X-API-Key": SECRET},
    )
    assert r.status_code == 503
    assert r.json()["detail"] == "服务暂不可用，请稍后重试。"


def test_lifespan_runs_security_validation(monkeypatch):
    called = []
    monkeypatch.setattr(api, "validate_security_config", lambda: called.append(True))
    monkeypatch.setattr(api, "close_store", lambda: None)
    _healthy_index(monkeypatch)

    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200

    assert called == [True]


def test_validate_security_config_accepts_valid_config(monkeypatch):
    _enable_auth(monkeypatch)
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 30)
    monkeypatch.setattr(config, "CHAT_MAX_CONCURRENCY", 1)
    security.validate_security_config()

    monkeypatch.setattr(config, "CHAT_MAX_CONCURRENCY", 2)
    with pytest.raises(RuntimeError, match="CHAT_MAX_CONCURRENCY"):
        security.validate_security_config()


def test_rate_limit_returns_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 2)
    monkeypatch.setattr(api, "ask", _fake_ask)
    client = TestClient(api.app)
    payload = {"session_id": "s1", "question": "你好"}

    for _ in range(2):
        ok = client.post("/chat", json=payload)
        assert ok.status_code == 200
        assert ok.headers["X-RateLimit-Limit"] == "2"

    limited = client.post("/chat", json=payload)
    assert limited.status_code == 429
    assert limited.json()["detail"] == "请求过于频繁，请稍后重试"
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.headers["X-RateLimit-Limit"] == "2"
    assert limited.headers["X-RateLimit-Remaining"] == "0"
    assert int(limited.headers["X-RateLimit-Reset"]) >= 1


def test_rate_limit_bucket_is_per_api_key(monkeypatch):
    _enable_auth(monkeypatch, keys=(SECRET, OTHER))
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 1)
    monkeypatch.setattr(api, "ask", _fake_ask)
    client = TestClient(api.app)
    payload = {"session_id": "s1", "question": "你好"}

    first = client.post("/chat", json=payload, headers={"X-API-Key": SECRET})
    second = client.post("/chat", json=payload, headers={"X-API-Key": SECRET})
    other = client.post("/chat", json=payload, headers={"X-API-Key": OTHER})

    assert first.status_code == 200
    assert second.status_code == 429
    assert other.status_code == 200


def test_concurrent_chat_returns_503_when_slot_is_busy(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def blocking_ask(question, thread_id="default"):
        started.set()
        release.wait(timeout=5)
        return "ok", [], {"query": question, "retry_count": 0, "route": "chat"}

    monkeypatch.setattr(api, "ask", blocking_ask)
    payload = {"session_id": "s1", "question": "你好"}
    results = {}

    def first_request():
        results["first"] = TestClient(api.app).post("/chat", json=payload)

    thread = threading.Thread(target=first_request)
    thread.start()
    try:
        assert started.wait(timeout=5)
        busy = TestClient(api.app).post("/chat", json=payload)
        assert busy.status_code == 503
        assert busy.json()["detail"] == "当前请求较多，服务繁忙，请稍后重试"
        assert busy.headers.get("Retry-After") == "5"
    finally:
        release.set()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert results["first"].status_code == 200


def test_chat_request_length_limits(monkeypatch):
    monkeypatch.setattr(api, "ask", _fake_ask)
    client = TestClient(api.app)

    too_long_question = client.post(
        "/chat",
        json={"session_id": "s1", "question": "x" * 2001},
    )
    assert too_long_question.status_code == 422

    too_long_session = client.post(
        "/chat",
        json={"session_id": "s" * 129, "question": "你好"},
    )
    assert too_long_session.status_code == 422

    at_limit = client.post(
        "/chat",
        json={"session_id": "s" * 128, "question": "x" * 2000},
    )
    assert at_limit.status_code == 200


def test_auth_failure_logs_do_not_include_api_key(monkeypatch):
    _enable_auth(monkeypatch)
    wrong = "wrong-" + SECRET
    with captured_logs() as logs:
        r = TestClient(api.app).post(
            "/chat",
            json={"session_id": "s1", "question": "你好"},
            headers={"X-API-Key": wrong},
        )

    assert r.status_code == 401
    text = "\n".join(logs.lines)
    assert SECRET not in text
    assert wrong not in text
    events = [json.loads(line) for line in logs.lines]
    failed = [event for event in events if event["event"] == "auth_failed"]
    assert len(failed) == 1
    assert failed[0]["reason"] == "invalid"
    assert len(failed[0]["key_fingerprint"]) == 16


def test_redact_masks_configured_api_keys(monkeypatch):
    monkeypatch.setattr(config, "API_KEYS", (SECRET,))
    text = redact(f"X-API-Key: {SECRET} Authorization: Bearer topsecret")
    assert SECRET not in text
    assert "topsecret" not in text
    assert "[REDACTED]" in text


def test_sliding_window_limiter_prunes_expired_buckets_and_caps_size(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(security.time, "monotonic", lambda: clock["now"])
    limiter = security.SlidingWindowLimiter(window_seconds=60.0, max_buckets=2)

    limiter.check("a")
    clock["now"] = 61.0
    limiter.check("b")
    assert list(limiter._buckets) == ["a", "b"]

    clock["now"] = 62.0
    limiter.check("c")
    assert list(limiter._buckets) == ["b", "c"]

    clock["now"] = 63.0
    limiter.check("b")
    assert list(limiter._buckets) == ["c", "b"]

    clock["now"] = 64.0
    limiter.check("d")
    assert list(limiter._buckets) == ["b", "d"]


def test_sliding_window_limiter_refunds_last_quota(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 1)
    limiter = security.SlidingWindowLimiter()

    assert limiter.check("x").allowed
    assert not limiter.check("x").allowed

    limiter.refund_last("x")
    assert limiter.check("x").allowed
    limiter.refund_last("unknown")


def test_auth_failure_is_rate_limited_by_ip(monkeypatch):
    _enable_auth(monkeypatch)
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 2)
    monkeypatch.setattr(api, "ask", _fake_ask)
    client = TestClient(api.app)
    payload = {"session_id": "s1", "question": "你好"}

    for _ in range(2):
        assert client.post("/chat", json=payload).status_code == 401

    limited = client.post("/chat", json=payload)
    assert limited.status_code == 429
    assert limited.json()["detail"] == "请求过于频繁，请稍后重试"
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.headers["X-RateLimit-Limit"] == "2"
    assert limited.headers["X-RateLimit-Remaining"] == "0"

    # 失败尝试只消耗 IP 的预鉴权桶，不占用正确 Key 的请求配额。
    ok = client.post("/chat", json=payload, headers={"X-API-Key": SECRET})
    assert ok.status_code == 200


def test_busy_chat_does_not_consume_rate_limit_quota(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 2)
    started = threading.Event()
    release = threading.Event()

    def blocking_ask(question, thread_id="default"):
        started.set()
        release.wait(timeout=5)
        return "ok", [], {"query": question, "retry_count": 0, "route": "chat"}

    monkeypatch.setattr(api, "ask", blocking_ask)
    payload = {"session_id": "s1", "question": "你好"}
    first = {}

    def first_request():
        first["response"] = TestClient(api.app).post("/chat", json=payload)

    thread = threading.Thread(target=first_request)
    thread.start()
    try:
        assert started.wait(timeout=5)
        busy = TestClient(api.app).post("/chat", json=payload)
        assert busy.status_code == 503
    finally:
        release.set()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert first["response"].status_code == 200
    # 第二个请求没有执行，不应占用 2 次配额；若占用，这里会是 429。
    assert TestClient(api.app).post("/chat", json=payload).status_code == 200
