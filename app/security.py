"""API Key 鉴权、内存限流和并发保护。

当前服务的 Qdrant local / SQLite 只能单进程访问，因此限流桶和并发信号量
都放在进程内。若以后改为多 worker 或 Qdrant Server，需要把限流状态迁到
Redis 等共享存储，否则每个 worker 会各自计数。
"""

from __future__ import annotations

import hashlib
import logging
import math
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, Response, status
from fastapi.security import APIKeyHeader

from app import config
from app.observability import log_event

WINDOW_SECONDS = 60.0
CHAT_BUSY_RETRY_AFTER = 5

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    scheme_name="ApiKey",
)


@dataclass(frozen=True)
class AuthContext:
    """鉴权后的请求身份；identity 只包含 Key 指纹或 IP，不包含原始 Key。"""

    identity: str
    authenticated: bool


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_after: int
    retry_after: int = 0


def validate_security_config() -> None:
    """启动时做 fail-fast 校验；配置错误时拒绝启动，而不是悄悄放行。"""
    if config.API_AUTH_ENABLED and not config.API_KEYS:
        raise RuntimeError(
            "API_AUTH_ENABLED=true 但 API_KEYS 为空；请至少配置一个 API Key。"
        )
    if config.RATE_LIMIT_PER_MINUTE < 1:
        raise RuntimeError("RATE_LIMIT_PER_MINUTE 必须是大于 0 的整数。")
    if config.CHAT_MAX_CONCURRENCY < 1:
        raise RuntimeError("CHAT_MAX_CONCURRENCY 必须是大于 0 的整数。")


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"


def _client_identity(request: Request) -> str:
    return f"ip:{_client_ip(request)}"


def _key_fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _keys_equal(provided: str, expected: str) -> bool:
    return secrets.compare_digest(
        provided.encode("utf-8"),
        expected.encode("utf-8"),
    )


def require_api_key(
    request: Request,
    provided: str | None = Depends(api_key_header),
) -> AuthContext:
    """校验 X-API-Key；关闭鉴权时仍返回一个基于 IP 的限流身份。"""
    if not config.API_AUTH_ENABLED:
        return AuthContext(identity=_client_identity(request), authenticated=False)

    keys = tuple(config.API_KEYS or ())
    if not keys:
        log_event(
            "security_config_error",
            level=logging.ERROR,
            reason="api_keys_empty",
            path=request.url.path,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="服务暂不可用，请稍后重试。",
        )

    candidate = (provided or "").strip()
    if not candidate:
        log_event(
            "auth_failed",
            level=logging.WARNING,
            reason="missing",
            path=request.url.path,
            client_ip=_client_ip(request),
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API Key 缺失或无效",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    matched = False
    for key in keys:
        if _keys_equal(candidate, key):
            matched = True

    if not matched:
        log_event(
            "auth_failed",
            level=logging.WARNING,
            reason="invalid",
            path=request.url.path,
            client_ip=_client_ip(request),
            key_fingerprint=_key_fingerprint(candidate),
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API Key 缺失或无效",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    fingerprint = _key_fingerprint(candidate)
    return AuthContext(identity=f"key:{fingerprint}", authenticated=True)


class SlidingWindowLimiter:
    """线程安全的内存滑动窗口限流器（60 秒窗口）。"""

    def __init__(self, window_seconds: float = WINDOW_SECONDS) -> None:
        self._window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, identity: str) -> RateLimitDecision:
        limit = max(1, int(config.RATE_LIMIT_PER_MINUTE))
        now = time.monotonic()
        cutoff = now - self._window_seconds

        with self._lock:
            bucket = self._buckets.setdefault(identity, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                oldest = bucket[0]
                retry_after = max(
                    1,
                    math.ceil(self._window_seconds - (now - oldest)),
                )
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_after=retry_after,
                    retry_after=retry_after,
                )

            bucket.append(now)
            remaining = max(0, limit - len(bucket))
            reset_after = max(
                0,
                math.ceil(self._window_seconds - (now - bucket[0])),
            )
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=remaining,
                reset_after=reset_after,
            )

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = SlidingWindowLimiter()


def _rate_limit_headers(decision: RateLimitDecision) -> dict[str, str]:
    return {
        "X-RateLimit-Limit": str(decision.limit),
        "X-RateLimit-Remaining": str(decision.remaining),
        "X-RateLimit-Reset": str(decision.reset_after),
    }


def enforce_rate_limit(identity: str, response: Response) -> None:
    decision = rate_limiter.check(identity)
    headers = _rate_limit_headers(decision)
    if not decision.allowed:
        log_event(
            "rate_limited",
            level=logging.WARNING,
            identity=identity,
            limit=decision.limit,
            retry_after=decision.retry_after,
        )
        headers["Retry-After"] = str(decision.retry_after)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="请求过于频繁，请稍后重试",
            headers=headers,
        )

    for name, value in headers.items():
        response.headers[name] = value


def _concurrency_limit() -> int:
    return max(1, int(config.CHAT_MAX_CONCURRENCY))


chat_semaphore = threading.BoundedSemaphore(_concurrency_limit())


def acquire_chat_slot() -> bool:
    """非阻塞获取一个 /chat 执行槽位；获取失败时由接口返回 503。"""
    return chat_semaphore.acquire(blocking=False)


def release_chat_slot() -> None:
    chat_semaphore.release()


def reset_security_state() -> None:
    """清空限流桶并重建信号量，仅供测试隔离使用。"""
    global chat_semaphore
    rate_limiter.reset()
    chat_semaphore = threading.BoundedSemaphore(_concurrency_limit())
