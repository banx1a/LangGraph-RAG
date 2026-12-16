"""Gradio 前端调用 FastAPI 的轻量 HTTP 客户端。

这个模块只依赖 httpx，不依赖 gradio、LangChain 或任何模型库，
因此可以在 CI 中单独测试，也不会把 API Key 带到浏览器端。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import httpx
from dotenv import dotenv_values

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 180.0
PROJECT_ROOT = Path(__file__).resolve().parent.parent
UI_ENV_FILE = PROJECT_ROOT / ".env"
UI_ENV_KEYS = ("RAG_API_KEY", "RAG_API_URL", "RAG_REQUEST_TIMEOUT")


class ApiError(Exception):
    """可以直接展示给用户的 API 错误，不包含堆栈或密钥。"""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ChatResult:
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    route: str = "rag"
    query: str = ""
    retry_count: int = 0
    latency_ms: int = 0
    request_id: str = ""


def load_ui_env(path: Path | str | None = None) -> None:
    """从项目根 .env 只读取 UI 白名单变量；进程环境变量优先。

    UI 只应看到 RAG_API_KEY / RAG_API_URL / RAG_REQUEST_TIMEOUT，
    不应把 LLM 的 API Key 等后端配置带进前端进程。
    """
    file_path = Path(path) if path is not None else UI_ENV_FILE
    try:
        values = dotenv_values(file_path)
    except OSError:
        return

    for key in UI_ENV_KEYS:
        if key in os.environ:
            continue
        value = (values.get(key) or "").strip()
        if value:
            os.environ[key] = value


def get_api_url() -> str:
    value = (os.getenv("RAG_API_URL") or DEFAULT_API_URL).strip().rstrip("/")
    return value or DEFAULT_API_URL


def get_api_key() -> str:
    return os.getenv("RAG_API_KEY", "").strip()


def get_timeout_seconds() -> float:
    raw = os.getenv("RAG_REQUEST_TIMEOUT", "")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS


def _headers(api_key: str | None = None) -> dict[str, str]:
    key = get_api_key() if api_key is None else str(api_key).strip()
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if key:
        # P1-D 启用 API Key 鉴权后，由 UI 服务端代发，浏览器端永远看不到这个值。
        headers["X-API-Key"] = key
    return headers


def _error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return ""
    if isinstance(data, dict) and isinstance(data.get("detail"), str):
        return data["detail"].strip()[:300]
    return ""


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@lru_cache(maxsize=1)
def _default_client() -> httpx.Client:
    """复用连接池；每次请求单独传超时，连接错误后 httpx 会自行重连。"""
    return httpx.Client()


def _retry_after_message(prefix: str, response: httpx.Response) -> str:
    retry_after = (response.headers.get("Retry-After") or "").strip()
    if retry_after.isdigit() and int(retry_after) > 0:
        return f"{prefix}，请约 {retry_after} 秒后重试。"
    return f"{prefix}，请稍后重试。"


def ask_api(
    question: str,
    session_id: str,
    *,
    api_url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
    transport: httpx.BaseTransport | None = None,
) -> ChatResult:
    """发送一轮问题并解析 /chat 响应。"""
    text = str(question or "").strip()
    sid = str(session_id or "").strip()
    if not text:
        raise ApiError("请输入问题。")
    if not sid:
        raise ApiError("会话 ID 缺失，请点击“新对话”后重试。")

    base = (api_url if api_url is not None else get_api_url()).strip().rstrip("/")
    base = base or DEFAULT_API_URL
    if not base.startswith(("http://", "https://")):
        raise ApiError("RAG_API_URL 配置无效，应类似 http://127.0.0.1:8000。")
    timeout_seconds = timeout if timeout is not None else get_timeout_seconds()
    request_timeout = httpx.Timeout(timeout_seconds, connect=5.0)

    try:
        payload = {"session_id": sid, "question": text}
        headers = _headers(api_key)
        if transport is not None:
            with httpx.Client(timeout=request_timeout, transport=transport) as client:
                response = client.post(
                    f"{base}/chat", json=payload, headers=headers
                )
        else:
            response = _default_client().post(
                f"{base}/chat",
                json=payload,
                headers=headers,
                timeout=request_timeout,
            )
    except httpx.TimeoutException:
        raise ApiError(
            f"请求超时（超过 {timeout_seconds:g} 秒）。后端可能仍在处理，"
            "请稍后重试或查看 API 日志。"
        ) from None
    except httpx.ConnectError:
        raise ApiError(
            f"无法连接后端 API（{base}）。请确认 FastAPI 已启动并监听 8000 端口。"
        ) from None
    except httpx.RequestError:
        raise ApiError(
            "调用后端 API 失败，请检查网络或 RAG_API_URL 配置后重试。"
        ) from None

    request_id = (response.headers.get("X-Request-ID") or "").strip()
    if response.status_code in (401, 403):
        raise ApiError(
            "后端拒绝了请求：API 鉴权失败，请检查服务端 RAG_API_KEY 配置。",
            status_code=response.status_code,
        )
    if response.status_code == 422:
        raise ApiError(
            "请求参数不合法，请检查问题内容后重试。",
            status_code=response.status_code,
        )
    if response.status_code == 429:
        raise ApiError(
            _retry_after_message("请求过于频繁", response),
            status_code=response.status_code,
        )
    if response.status_code == 503:
        raise ApiError(
            _retry_after_message("服务繁忙", response),
            status_code=response.status_code,
        )
    if response.status_code >= 400:
        message = f"后端返回错误（HTTP {response.status_code}）。"
        detail = _error_detail(response)
        if detail:
            message += f" {detail}"
        elif request_id:
            message += f" request_id={request_id}"
        raise ApiError(message, status_code=response.status_code)

    try:
        data = response.json()
    except ValueError:
        raise ApiError(
            "后端返回了无法解析的响应。",
            status_code=response.status_code,
        ) from None
    if not isinstance(data, dict) or "answer" not in data:
        raise ApiError("后端响应缺少 answer 字段。", status_code=response.status_code)

    citations: list[dict[str, Any]] = []
    raw_citations = data.get("citations") or []
    if isinstance(raw_citations, list):
        for item in raw_citations:
            if isinstance(item, Mapping):
                citations.append(dict(item))

    return ChatResult(
        answer=str(data.get("answer") or ""),
        citations=citations,
        route=str(data.get("route") or "rag"),
        query=str(data.get("query") or ""),
        retry_count=_as_int(data.get("retry_count"), 0),
        latency_ms=_as_int(data.get("latency_ms"), 0),
        request_id=request_id,
    )
