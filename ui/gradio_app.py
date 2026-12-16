"""Gradio 前端：薄 HTTP 客户端，只负责展示与调用 FastAPI。

UI 进程不加载 BGE-M3 / reranker，也不直接访问 Qdrant / SQLite；
所有请求都由服务端通过 httpx 发到 FastAPI，因此不需要浏览器 CORS 配置，
API Key 也只存在于 UI 进程的服务端环境变量中。
"""

from __future__ import annotations

import html
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ui.api_client import ApiError, ChatResult, ask_api, load_ui_env

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 1000
DEFAULT_SERVER_NAME = "127.0.0.1"
DEFAULT_SERVER_PORT = 7860

ROUTE_LABELS = {
    "rag": "知识库检索",
    "chat": "闲聊",
    "meta": "会话元问题",
}

EMPTY_CITATIONS = "提问后，这里会显示来源文件、页码、分类和片段。"
EMPTY_META = "提问后，这里会显示 route、改写后的 query、重试次数、请求 ID 和耗时。"
EMPTY_SESSION = "会话：发送第一条消息时创建"


def _escape(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=False)


def _inline_citations(citations: list[dict[str, Any]]) -> str:
    lines = []
    for position, citation in enumerate(citations, 1):
        index = citation.get("index", position)
        source = _escape(citation.get("source") or "未知来源")
        page = citation.get("page", "?")
        lines.append(f"[{index}] {source} · 第 {page} 页")
    return "\n".join(lines)


def format_assistant_message(answer: str, citations: list[dict[str, Any]]) -> str:
    text = (answer or "").strip() or "（模型返回了空回答）"
    if not citations:
        return text
    return f"{text}\n\n---\n**引用来源**\n\n{_inline_citations(citations)}"


def format_citations_markdown(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return "本次回答没有引用检索文档（例如闲聊或元问题）。"
    blocks = []
    for position, citation in enumerate(citations, 1):
        index = citation.get("index", position)
        source = _escape(citation.get("source") or "未知来源")
        page = citation.get("page", "?")
        category = _escape(citation.get("category") or "unknown")
        snippet = " ".join(str(citation.get("snippet") or "").split())
        if len(snippet) > 400:
            snippet = snippet[:400] + "…"
        snippet = _escape(snippet) or "（无片段）"
        blocks.append(
            f"**[{index}] {source}**\n\n"
            f"- 页码：第 {page} 页\n"
            f"- 分类：`{category}`\n\n"
            f"> {snippet}"
        )
    return "\n\n".join(blocks)


def format_meta_markdown(result: ChatResult) -> str:
    route = result.route or "unknown"
    label = ROUTE_LABELS.get(route, "")
    route_text = f"`{_escape(route)}`" + (f"（{label}）" if label else "")
    lines = [
        f"- **路由**：{route_text}",
        f"- **检索查询**：{_escape(result.query) or '（无）'}",
        f"- **重试次数**：{result.retry_count}",
        f"- **耗时**：{result.latency_ms} ms",
    ]
    if result.request_id:
        lines.append(f"- **请求 ID**：`{_escape(result.request_id)}`")
    return "\n".join(lines)


def format_session_markdown(session_id: str | None) -> str:
    if not session_id:
        return EMPTY_SESSION
    return f"会话 ID：`{_escape(session_id)}`"


def _error_markdown(message: str) -> str:
    return f"⚠️ {message}"


def new_session_id() -> str:
    return uuid.uuid4().hex


def chat(
    question: str,
    history: list[dict[str, Any]] | None,
    session_id: str | None,
    citations_md: str,
    meta_md: str,
    session_md: str,
    error_md: str,
):
    """发送一轮问题；失败时保留原对话并把问题放回输入框。"""
    history = list(history or [])
    text = (question or "").strip()
    if not text:
        return (
            history,
            "",
            session_id,
            citations_md,
            meta_md,
            session_md,
            _error_markdown("请输入问题后再发送。"),
        )
    if len(text) > MAX_QUESTION_CHARS:
        return (
            history,
            question,
            session_id,
            citations_md,
            meta_md,
            session_md,
            _error_markdown(
                f"问题过长（{len(text)} 字），请控制在 {MAX_QUESTION_CHARS} 字以内。"
            ),
        )

    sid = str(session_id or "").strip() or new_session_id()
    try:
        result = ask_api(text, sid)
    except ApiError as exc:
        return (
            history,
            question,
            session_id,
            citations_md,
            meta_md,
            session_md,
            _error_markdown(exc.message),
        )
    except Exception:
        logger.exception("Gradio chat handler failed unexpectedly")
        return (
            history,
            question,
            session_id,
            citations_md,
            meta_md,
            session_md,
            _error_markdown("前端处理请求时发生意外错误，请查看 UI 终端日志后重试。"),
        )

    history.append({"role": "user", "content": text})
    history.append(
        {
            "role": "assistant",
            "content": format_assistant_message(result.answer, result.citations),
        }
    )
    return (
        history,
        "",
        sid,
        format_citations_markdown(result.citations),
        format_meta_markdown(result),
        format_session_markdown(sid),
        "",
    )


def new_conversation():
    sid = new_session_id()
    return (
        [],
        "",
        sid,
        EMPTY_CITATIONS,
        EMPTY_META,
        format_session_markdown(sid),
        "",
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(
        title="LangGraph RAG 文档问答",
        fill_width=True,
        analytics_enabled=False,
    ) as demo:
        gr.Markdown(
            "# 📚 LangGraph RAG 文档问答\n\n"
            "问题路由 → 查询改写 → 混合检索 → 文档评分 → 回答 / 拒答。"
            "支持多轮追问、引用溯源和知识库外问题拒答。"
        )
        session_state = gr.State(None)

        with gr.Row():
            with gr.Column(scale=3, min_width=460):
                chatbot = gr.Chatbot(
                    label="对话",
                    value=[],
                    height=560,
                    layout="bubble",
                    placeholder="输入问题开始对话；同一会话支持多轮追问。",
                    feedback_options=None,
                    buttons=["copy"],
                )
                with gr.Row():
                    question = gr.Textbox(
                        label="你的问题",
                        placeholder="例如：实验室发生火灾应该怎么处理？",
                        lines=2,
                        max_lines=5,
                        max_length=MAX_QUESTION_CHARS,
                        scale=4,
                        autofocus=True,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)
                reset_btn = gr.Button("🆕 新对话", variant="secondary")
                gr.Examples(
                    examples=[
                        ["实验室发生火灾应该怎么处理？"],
                        ["你好，你能做什么？"],
                        ["我刚才问了什么？"],
                    ],
                    example_labels=[
                        "知识库问答（rag）",
                        "闲聊（chat）",
                        "多轮元问题（meta）",
                    ],
                    inputs=[question],
                    label="示例问题（点击填入）",
                )
            with gr.Column(scale=2, min_width=320):
                with gr.Accordion("引用来源（最新一轮）", open=True):
                    citations_view = gr.Markdown(value=EMPTY_CITATIONS)
                with gr.Accordion("本轮检索信息", open=True):
                    meta_view = gr.Markdown(value=EMPTY_META)
                session_view = gr.Markdown(value=EMPTY_SESSION)
                error_view = gr.Markdown(value="")

        gr.Markdown(
            "> 前端只是 FastAPI 的薄客户端：不加载本地模型；API Key 仅在 UI 服务端读取，不会发送到浏览器。"
            "首次知识库问答需要加载模型，可能等待 20–60 秒；"
            "新对话会生成新的 session ID，历史与旧会话隔离。"
        )

        chat_inputs = [
            question,
            chatbot,
            session_state,
            citations_view,
            meta_view,
            session_view,
            error_view,
        ]
        chat_outputs = [
            chatbot,
            question,
            session_state,
            citations_view,
            meta_view,
            session_view,
            error_view,
        ]
        send_event = dict(
            fn=chat,
            inputs=chat_inputs,
            outputs=chat_outputs,
            api_name="chat",
            concurrency_id="rag-api",
            concurrency_limit=1,
        )
        question.submit(**send_event, trigger_mode="once")
        send_btn.click(**send_event, trigger_mode="once")
        reset_btn.click(
            fn=new_conversation,
            inputs=None,
            outputs=chat_outputs,
            api_name="new_conversation",
            concurrency_id="rag-api",
            concurrency_limit=1,
        )
    return demo


def main() -> None:
    load_ui_env()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    host = os.getenv("GRADIO_SERVER_NAME", DEFAULT_SERVER_NAME).strip() or DEFAULT_SERVER_NAME
    try:
        port = int(os.getenv("GRADIO_SERVER_PORT", str(DEFAULT_SERVER_PORT)))
    except ValueError:
        port = DEFAULT_SERVER_PORT
    share = os.getenv("GRADIO_SHARE", "false").strip().lower() in {"1", "true", "yes"}
    inbrowser = os.getenv("GRADIO_INBROWSER", "false").strip().lower() in {"1", "true", "yes"}

    if host not in {"127.0.0.1", "localhost", "::1"}:
        logger.warning(
            "GRADIO_SERVER_NAME=%s：UI 默认没有登录鉴权，公网暴露前请加鉴权/反向代理。",
            host,
        )

    demo = build_demo()
    demo.queue(default_concurrency_limit=1).launch(
        server_name=host,
        server_port=port,
        share=share,
        show_error=False,
        inbrowser=inbrowser,
    )


if __name__ == "__main__":
    main()
