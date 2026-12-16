import time
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from app import config
from app.graph import ask
from app.observability import (
    configure_logging,
    get_request_id,
    log_event,
    log_exception,
    new_request_id,
    normalize_request_id,
    reset_request_id,
    set_request_id,
)
from app.rag import build_citations
from app.schemas import ChatRequest, ChatResponse
from app.security import (
    AuthContext,
    acquire_chat_slot,
    enforce_rate_limit,
    release_chat_slot,
    require_api_key,
    validate_security_config,
)
from app.store import close_store

configure_logging()


class UTF8JSONResponse(JSONResponse):
    """显式声明 UTF-8，避免 Windows PowerShell 5.1 把中文按 Latin-1 解码。"""

    media_type = "application/json; charset=utf-8"


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_security_config()
    yield
    close_store()


app = FastAPI(
    title="LangGraph RAG API",
    version="4.0.0",
    default_response_class=UTF8JSONResponse,
    lifespan=lifespan,
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = normalize_request_id(request.headers.get("X-Request-ID")) or new_request_id()
    request.state.request_id = request_id
    token = set_request_id(request_id)
    try:
        try:
            response = await call_next(request)
        except Exception as exc:
            log_exception(
                "http_error",
                exc,
                path=request.url.path,
                method=request.method,
            )
            response = UTF8JSONResponse(
                status_code=500,
                content={"detail": f"服务内部错误，请稍后重试。request_id={request_id}"},
            )
    finally:
        reset_request_id(token)
    response.headers["X-Request-ID"] = request_id
    return response


def _clip(value, limit: int) -> str:
    return str(value or "")[:limit]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "collection": config.COLLECTION_NAME_V2,
        "model": config.LLM_MODEL,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    request: Request,
    response: Response,
    auth: AuthContext = Depends(require_api_key),
):
    start = time.perf_counter()
    request_id = (
        getattr(request.state, "request_id", None)
        or get_request_id()
        or new_request_id()
    )

    enforce_rate_limit(auth.identity, response)

    if not acquire_chat_slot():
        log_event(
            "chat_busy",
            level=logging.WARNING,
            request_id=request_id,
            session_id=_clip(req.session_id, 128),
            identity=auth.identity,
            max_concurrency=config.CHAT_MAX_CONCURRENCY,
        )
        raise HTTPException(
            status_code=503,
            detail="当前请求较多，服务繁忙，请稍后重试",
            headers={"Retry-After": "5"},
        )

    try:
        try:
            answer, docs, state = ask(
                req.question,
                thread_id=req.session_id,
            )
        except Exception as exc:
            log_exception(
                "chat_error",
                exc,
                request_id=request_id,
                session_id=_clip(req.session_id, 128),
                status="error",
            )
            raise HTTPException(
                status_code=500,
                detail=f"服务内部错误，请稍后重试。request_id={request_id}",
            ) from exc
    finally:
        release_chat_slot()

    citations = build_citations(docs)
    latency_ms = int((time.perf_counter() - start) * 1000)
    trace = state.get("trace") or []
    node_ms = [
        {"node": str(item.get("node", "")), "ms": item.get("ms")}
        for item in trace
        if isinstance(item, dict)
    ]
    log_event(
        "chat",
        request_id=request_id,
        session_id=_clip(req.session_id, 128),
        status="ok",
        route=state.get("route", "rag"),
        query=_clip(state.get("query", ""), 200),
        retry_count=state.get("retry_count", 0),
        latency_ms=latency_ms,
        citations=len(citations),
        node_ms=node_ms,
    )

    return {
        "answer": answer,
        "citations": citations,
        "route": state.get("route", "rag"),
        "query": state.get("query", ""),
        "retry_count": state.get("retry_count", 0),
        "latency_ms": latency_ms,
    }
