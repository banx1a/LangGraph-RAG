import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app import config
from app.graph import ask
from app.rag import build_citations
from app.schemas import ChatRequest, ChatResponse
from app.store import close_store


class UTF8JSONResponse(JSONResponse):
    """显式声明 UTF-8，避免 Windows PowerShell 5.1 把中文按 Latin-1 解码。"""

    media_type = "application/json; charset=utf-8"


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    close_store()


app = FastAPI(
    title="LangGraph RAG API",
    version="4.0.0",
    default_response_class=UTF8JSONResponse,
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "collection": config.COLLECTION_NAME_V2,
        "model": config.LLM_MODEL,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    start = time.perf_counter()

    try:
        answer, docs, state = ask(
            req.question,
            thread_id=req.session_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    citations = build_citations(docs)
    latency_ms = int((time.perf_counter() - start) * 1000)

    return {
        "answer": answer,
        "citations": citations,
        "route": state.get("route", "rag"),
        "query": state["query"],
        "retry_count": state["retry_count"],
        "latency_ms": latency_ms,
    }
