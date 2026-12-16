import json
import logging
import os
import re
import sys
import traceback
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from app import config

logger = logging.getLogger("rag")
_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(authorization|api[_-]?key|access[_-]?token|token)\b\s*[:=]\s*"
    r"(?:Bearer\s+)?[^\s,;\"'}]+"
)
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")


def redact(text: Any) -> str:
    """隐藏日志里可能出现的 API Key、Authorization 等敏感值。"""
    value = "" if text is None else str(text)
    api_keys = getattr(config, "API_KEYS", ()) or ()
    if isinstance(api_keys, str):
        api_keys = (api_keys,)
    for secret in (getattr(config, "DEEPSEEK_API_KEY", ""), *api_keys):
        if secret:
            value = value.replace(str(secret), "[REDACTED]")
    value = _SECRET_ASSIGNMENT_RE.sub(r"\1=[REDACTED]", value)
    value = _SK_RE.sub("[REDACTED]", value)
    return value


class JsonFormatter(logging.Formatter):
    """把一条日志序列化成一行 JSON，方便被日志系统采集。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        event_data = getattr(record, "event_data", None)
        if isinstance(event_data, dict):
            payload.update(event_data)
        if record.exc_info:
            payload["traceback"] = self.formatException(record.exc_info)
        elif record.exc_text:
            payload["traceback"] = record.exc_text
        return redact(json.dumps(payload, ensure_ascii=False, default=str))


def configure_logging(level: str | int | None = None) -> None:
    """初始化应用日志：只向 stdout 输出 JSON 行，不记录 uvicorn 访问日志之外的内容。"""
    log_level = level if level is not None else os.getenv("LOG_LEVEL", "INFO").upper()
    logger.setLevel(log_level)
    if any(getattr(handler, "_rag_json_handler", False) for handler in logger.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._rag_json_handler = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.propagate = False


def new_request_id() -> str:
    return uuid.uuid4().hex


def normalize_request_id(value: str | None) -> str | None:
    """只接受安全字符并限制长度，避免把请求头里的任意内容带入日志。"""
    if not value:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9._:-]", "", value.strip())[:128]
    return cleaned or None


def set_request_id(request_id: str):
    return _request_id.set(request_id)


def reset_request_id(token) -> None:
    _request_id.reset(token)


def get_request_id() -> str | None:
    return _request_id.get()


def log_event(event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    """写一条带统一字段的结构化日志；未显式传入 request_id 时自动从上下文补充。"""
    payload = dict(fields)
    if "request_id" not in payload:
        current = get_request_id()
        if current:
            payload["request_id"] = current
    logger.log(level, event, extra={"event_data": {"event": event, **payload}})


def log_exception(event: str, exc: BaseException, **fields: Any) -> None:
    """记录脱敏后的异常类型、消息和 traceback，不接受未清洗的异常对象。"""
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    log_event(
        event,
        level=logging.ERROR,
        error_type=type(exc).__name__,
        error=redact(str(exc)),
        traceback=redact(tb),
        **fields,
    )
