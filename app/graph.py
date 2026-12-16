import logging
from functools import lru_cache, wraps
from time import perf_counter

from langgraph.graph import StateGraph, START, END

from app import config, checkpointer
from app.observability import log_event, redact
from app.llm import get_llm
from app.prompts import (
    REWRITE_PROMPT,
    GRADE_PROMPT,
    GENERATE_PROMPT,
    ROUTE_PROMPT,
    DIRECT_PROMPT,
)
from app.state import RAGState, GradeResult, RouteResult
from app.sources import source_name
from app.store import get_store
from app.retriever import hybrid_search
from app.checkpointer import get_checkpointer

def traced(name, fn):
    """包装图节点：执行后把节点名和耗时追加到 state['trace']。"""
    @wraps(fn)
    def wrapper(state):
        start = perf_counter()
        update = fn(state)
        elapsed_ms = round((perf_counter() - start) * 1000, 2)
        trace = list(state.get("trace") or [])
        trace.append({"node": name, "ms": elapsed_ms})
        if isinstance(update, dict):
            return {**update, "trace": trace}
        return update

    return wrapper

def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def _source_name(doc) -> str:
    return source_name(doc.metadata.get("source"))


def _page_number(doc) -> int:
    try:
        return int(doc.metadata.get("page", 0)) + 1
    except (TypeError, ValueError):
        return 0


def _format_docs(docs) -> str:
    blocks = []
    for i, doc in enumerate(docs, 1):
        blocks.append(
            f"[{i}] {_source_name(doc)} 第{_page_number(doc)}页\n"
            f"{doc.page_content[:config.GRADE_DOC_CHARS]}"
        )
    return "\n\n".join(blocks)


def _dedupe_docs(docs):
    seen = set()
    unique = []
    for doc in docs:
        key = doc.metadata.get("chunk_id") or doc.page_content[:80]
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
    return unique

def _format_history(history) -> str:
    recent = (history or [])[-config.MAX_HISTORY_TURNS:]

    if not recent:
        return "（无）"

    blocks = []
    for item in recent:
        blocks.append(
            f"用户：{item.get('question', '')}\n"
            f"助手：{item.get('answer', '')}"
        )

    return "\n\n".join(blocks)

@lru_cache(maxsize=1)
def get_grader():
    return get_llm().with_structured_output(GradeResult)


@lru_cache(maxsize=1)
def get_router():
    return get_llm().with_structured_output(RouteResult)


def route_question(state: RAGState):
    question = state["question"]
    history_text = _format_history(state.get("history", []))

    try:
        result = get_router().invoke(
            ROUTE_PROMPT.format_messages(
                question=question,
                history=history_text,
            )
        )
        if isinstance(result, dict):
            route = str(result.get("route", "rag")).strip().lower()
            reason = str(result.get("reason", ""))
        else:
            route = str(getattr(result, "route", "rag")).strip().lower()
            reason = str(getattr(result, "reason", ""))

        if route not in {"rag", "chat", "meta"}:
            route = "rag"
            reason = reason or "invalid route, fallback to rag"
    except Exception as exc:
        log_event(
            "node_fallback",
            level=logging.WARNING,
            node="route_question",
            error_type=type(exc).__name__,
            reason=redact(str(exc)),
        )
        route = "rag"
        reason = f"route failed: {exc}"

    return {
        "route": route,
        "route_reason": reason,
    }


def route_after_question(state: RAGState):
    if state.get("route") in {"chat", "meta"}:
        return "direct_answer"
    return "rewrite"


def direct_answer(state: RAGState):
    history_text = _format_history(state.get("history", []))

    try:
        response = get_llm().invoke(
            DIRECT_PROMPT.format_messages(
                question=state["question"],
                history=history_text,
            )
        )
        answer = _content_to_text(response.content).strip()
    except Exception as exc:
        log_event(
            "node_fallback",
            level=logging.WARNING,
            node="direct_answer",
            error_type=type(exc).__name__,
            reason=redact(str(exc)),
        )
        answer = "抱歉，我暂时无法回答，请稍后再试。"

    return {
        "answer": answer or "抱歉，我暂时无法回答，请稍后再试。"
    }


def rewrite_query(state: RAGState):
    question = state["question"]
    history_text = _format_history(state.get("history", []))

    try:
        response = get_llm().invoke(
            REWRITE_PROMPT.format_messages(
                question=question,
                history=history_text,
            )
        )
        query = _content_to_text(response.content).strip()
    except Exception as exc:
        log_event(
            "node_fallback",
            level=logging.WARNING,
            node="rewrite",
            error_type=type(exc).__name__,
            reason=redact(str(exc)),
        )
        query = question

    if not query:
        query = question

    return {
        "query": query,
        "retry_count": state.get("retry_count", 0) + 1,
    }


def retrieve(state: RAGState):
    docs = hybrid_search(
        state["query"],
        top_k=config.RERANK_TOP_K,
    )
    return {"docs": _dedupe_docs(docs)}


def grade_documents(state: RAGState):
    docs = state.get("docs", [])

    if not docs:
        return {
            "relevant_docs": [],
            "grade_reason": "no retrieved docs",
        }

    try:
        result = get_grader().invoke(
            GRADE_PROMPT.format_messages(
                question=state["question"],
                docs=_format_docs(docs),
            )
        )

        if isinstance(result, dict):
            indices = result.get("relevant_indices", [])
            reason = result.get("reason", "")
        else:
            indices = result.relevant_indices
            reason = result.reason

        valid_indices = sorted(
            {i for i in indices if 1 <= i <= len(docs)}
        )
        relevant = [docs[i - 1] for i in valid_indices]

        return {
            "relevant_docs": relevant,
            "grade_reason": reason,
        }

    except Exception as exc:
        # 评分器失败时不要直接把问题判死，先保留全部文档
        log_event(
            "node_fallback",
            level=logging.WARNING,
            node="grade",
            error_type=type(exc).__name__,
            reason=redact(str(exc)),
        )
        return {
            "relevant_docs": docs,
            "grade_reason": f"grade failed: {exc}",
        }


def generate(state: RAGState):
    docs = state.get("relevant_docs") or state.get("docs", [])

    if not docs:
        return {"answer": "资料中未找到相关内容。"}

    context = "\n\n".join(
        f"[{i}] {_source_name(doc)} 第{_page_number(doc)}页\n"
        f"{doc.page_content}"
        for i, doc in enumerate(docs, 1)
    )

    response = get_llm().invoke(
        GENERATE_PROMPT.format_messages(
            context=context,
            question=state["question"],
            history=_format_history(state.get("history", [])),
        )
    )

    return {"answer": _content_to_text(response.content)}


def no_answer(state: RAGState):
    return {"answer": "资料中未找到相关内容。"}


def route_after_grade(state: RAGState):
    if state.get("relevant_docs"):
        return "generate"

    if state.get("retry_count", 0) >= state.get(
        "max_retries", config.MAX_RETRIES
    ):
        return "no_answer"

    return "rewrite"


@lru_cache(maxsize=1)
def build_graph():
    builder = StateGraph(RAGState)

    builder.add_node("route_question", traced("route_question", route_question))
    builder.add_node("direct_answer", traced("direct_answer", direct_answer))
    builder.add_node("rewrite", traced("rewrite", rewrite_query))
    builder.add_node("retrieve", traced("retrieve", retrieve))
    builder.add_node("grade", traced("grade", grade_documents))
    builder.add_node("generate", traced("generate", generate))
    builder.add_node("no_answer", traced("no_answer", no_answer))

    builder.add_edge(START, "route_question")
    builder.add_conditional_edges(
        "route_question",
        route_after_question,
        {
            "rewrite": "rewrite",
            "direct_answer": "direct_answer",
        },
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "grade")

    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "no_answer": "no_answer",
        },
    )

    builder.add_edge("generate", END)
    builder.add_edge("no_answer", END)
    builder.add_edge("direct_answer", END)

    return builder.compile(checkpointer = get_checkpointer())


def ask(question: str, thread_id: str = "default"):
    graph = build_graph()
    cfg = {"configurable": {"thread_id": thread_id}}

    # 从 checkpointer 读取这个会话之前的历史
    snapshot = graph.get_state(cfg)
    previous = snapshot.values if snapshot and snapshot.values else {}
    history = previous.get("history", [])

    initial_state = {
        "question": question,
        "query": question,
        "docs": [],
        "relevant_docs": [],
        "answer": "",
        "retry_count": 0,
        "max_retries": config.MAX_RETRIES,
        "grade_reason": "",
        "history": history,
        "route": "",
        "route_reason": "",
        "trace": [],
    }

    result = graph.invoke(initial_state, config=cfg)

    answer = result.get("answer", "")
    new_history = history + [
        {
            "question": question,
            "answer": answer,
        }
    ]
    graph.update_state(cfg, {"history": new_history})

    docs = result.get("relevant_docs") or result.get("docs", [])
    return answer, docs, result
