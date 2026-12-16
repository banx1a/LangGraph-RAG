import pytest

from app import config, security


@pytest.fixture(autouse=True)
def _reset_security_state(monkeypatch):
    """隔离本机 .env 与限流/并发状态，避免测试互相影响。"""
    monkeypatch.setattr(config, "API_AUTH_ENABLED", False)
    monkeypatch.setattr(config, "API_KEYS", ())
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 30)
    monkeypatch.setattr(config, "CHAT_MAX_CONCURRENCY", 1)
    security.reset_security_state()
    yield
    security.reset_security_state()
