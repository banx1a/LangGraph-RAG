"""UI 轻量 HTTP 客户端的单元测试（不导入 gradio，不调用真实 API）。"""

import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from ui.api_client import (
    ApiError,
    ask_api,
    get_api_url,
    get_timeout_seconds,
    load_ui_env,
)


def _handler(status_code=200, payload=None, headers=None):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            status_code,
            json=payload if payload is not None else {},
            headers=headers or {},
        )

    return handler, captured


@contextmanager
def _temp_env_file(content: str):
    path = Path(__file__).with_name(f".env.test.{uuid.uuid4().hex}")
    path.write_text(content, encoding="utf-8")
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def test_ask_api_sends_utf8_payload_and_parses_response():
    handler, captured = _handler(
        payload={
            "answer": "先疏散并报警。",
            "citations": [
                {
                    "index": 1,
                    "source": "09_上海商学院实验室安全手册.pdf",
                    "page": 460,
                    "category": "lab_safety",
                    "snippet": "发生火灾时……",
                }
            ],
            "route": "rag",
            "query": "实验室火灾处理",
            "retry_count": 1,
            "latency_ms": 1234,
        },
        headers={"X-Request-ID": "req-123"},
    )

    result = ask_api(
        "  实验室发生火灾应该怎么处理？  ",
        "sess-1",
        api_url="http://api.local:8000/",
        api_key="",
        transport=httpx.MockTransport(handler),
    )

    assert captured["url"] == "http://api.local:8000/chat"
    assert captured["json"] == {
        "session_id": "sess-1",
        "question": "实验室发生火灾应该怎么处理？",
    }
    assert captured["headers"]["content-type"] == "application/json; charset=utf-8"
    assert "x-api-key" not in captured["headers"]
    assert result.answer == "先疏散并报警。"
    assert result.citations[0]["page"] == 460
    assert result.route == "rag"
    assert result.query == "实验室火灾处理"
    assert result.retry_count == 1
    assert result.latency_ms == 1234
    assert result.request_id == "req-123"


def test_ask_api_adds_api_key_header_when_configured():
    handler, captured = _handler(payload={"answer": "ok"})

    ask_api(
        "你好",
        "sess-1",
        api_url="http://api.local:8000",
        api_key="secret-key",
        transport=httpx.MockTransport(handler),
    )

    assert captured["headers"]["x-api-key"] == "secret-key"


def test_ask_api_rejects_empty_question_without_network():
    with pytest.raises(ApiError, match="请输入问题"):
        ask_api("   ", "sess-1", api_url="http://api.local:8000")


def test_ask_api_rejects_invalid_base_url():
    with pytest.raises(ApiError, match="RAG_API_URL"):
        ask_api("你好", "sess-1", api_url="api.local:8000")


def test_ask_api_maps_connect_error_to_friendly_message():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ApiError) as exc_info:
        ask_api(
            "你好",
            "sess-1",
            api_url="http://api.local:8000",
            api_key="secret-key",
            transport=httpx.MockTransport(handler),
        )

    assert exc_info.value.status_code is None
    assert "无法连接后端 API" in exc_info.value.message
    assert "secret-key" not in exc_info.value.message


def test_ask_api_maps_timeout_to_friendly_message():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ApiError, match="请求超时"):
        ask_api(
            "你好",
            "sess-1",
            api_url="http://api.local:8000",
            timeout=12,
            transport=httpx.MockTransport(handler),
        )


def test_ask_api_surfaces_api_error_detail_and_status():
    handler, _ = _handler(
        status_code=500,
        payload={"detail": "服务内部错误，请稍后重试。request_id=req-500"},
        headers={"X-Request-ID": "req-500"},
    )

    with pytest.raises(ApiError) as exc_info:
        ask_api(
            "你好",
            "sess-1",
            api_url="http://api.local:8000",
            transport=httpx.MockTransport(handler),
        )

    assert exc_info.value.status_code == 500
    assert "request_id=req-500" in exc_info.value.message


def test_ask_api_maps_401_to_auth_message():
    handler, _ = _handler(status_code=401, payload={"detail": "Unauthorized"})

    with pytest.raises(ApiError) as exc_info:
        ask_api(
            "你好",
            "sess-1",
            api_url="http://api.local:8000",
            transport=httpx.MockTransport(handler),
        )

    assert exc_info.value.status_code == 401
    assert "鉴权失败" in exc_info.value.message


def test_ask_api_maps_429_to_rate_limit_message():
    handler, _ = _handler(
        status_code=429,
        payload={"detail": "请求过于频繁，请稍后重试"},
        headers={"Retry-After": "12"},
    )

    with pytest.raises(ApiError) as exc_info:
        ask_api(
            "你好",
            "sess-1",
            api_url="http://api.local:8000",
            transport=httpx.MockTransport(handler),
        )

    assert exc_info.value.status_code == 429
    assert "12" in exc_info.value.message
    assert "请求过于频繁" in exc_info.value.message


def test_ask_api_maps_503_to_busy_message_without_leaking_key():
    handler, _ = _handler(
        status_code=503,
        payload={"detail": "当前请求较多，服务繁忙，请稍后重试"},
        headers={"Retry-After": "7"},
    )

    with pytest.raises(ApiError) as exc_info:
        ask_api(
            "你好",
            "sess-1",
            api_url="http://api.local:8000",
            api_key="secret-key",
            transport=httpx.MockTransport(handler),
        )

    assert exc_info.value.status_code == 503
    assert "服务繁忙" in exc_info.value.message
    assert "7" in exc_info.value.message
    assert "secret-key" not in exc_info.value.message


def test_ask_api_handles_invalid_json():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"not json")
    )
    with pytest.raises(ApiError, match="无法解析"):
        ask_api(
            "你好",
            "sess-1",
            api_url="http://api.local:8000",
            transport=transport,
        )


def test_ui_env_helpers_fall_back_on_invalid_values(monkeypatch):
    monkeypatch.setenv("RAG_API_URL", "http://127.0.0.1:9000/")
    assert get_api_url() == "http://127.0.0.1:9000"

    monkeypatch.setenv("RAG_REQUEST_TIMEOUT", "not-a-number")
    assert get_timeout_seconds() == 180.0

    monkeypatch.setenv("RAG_REQUEST_TIMEOUT", "-5")
    assert get_timeout_seconds() == 180.0


def test_load_ui_env_reads_only_ui_whitelist(monkeypatch):
    for key in ("DEEPSEEK_API_KEY", "RAG_API_KEY", "RAG_API_URL"):
        monkeypatch.delenv(key, raising=False)

    with _temp_env_file(
        "DEEPSEEK_API_KEY=do-not-load\n"
        "RAG_API_KEY='ui-key-from-file'\n"
        "RAG_API_URL=http://127.0.0.1:9000\n"
    ) as env_file:
        load_ui_env(env_file)

    assert os.environ["RAG_API_KEY"] == "ui-key-from-file"
    assert os.environ["RAG_API_URL"] == "http://127.0.0.1:9000"
    assert os.environ.get("DEEPSEEK_API_KEY") is None


def test_load_ui_env_keeps_existing_process_env(monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", "from-process")

    with _temp_env_file("RAG_API_KEY=from-file\n") as env_file:
        load_ui_env(env_file)

    assert os.environ["RAG_API_KEY"] == "from-process"
