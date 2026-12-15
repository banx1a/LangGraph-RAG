#负责用户问题
#→ BGE-M3 编码
#→ Qdrant 检索 top_k
#→ 去重
#→ 拼接带 [1][2] 的 context
#→ 调 DeepSeek
# → 返回 answer + 来源 docs
from langchain_core.messages import SystemMessage, HumanMessage
from app import config
from app.llm import get_llm
from app.sources import source_name
from app.store import get_store


SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。

规则：
1. 只根据“资料”回答，不要使用资料以外的知识。
2. 资料中没有答案时，直接说“资料中未找到”，不要编造。
3. 回答尽量分点，每个结论后用 [1][2] 标注来源。
4. 不要输出资料中不存在的页码、文件名或事实。
"""


def _page_number(doc) -> int:
    try:
        return int(doc.metadata.get("page", 0)) + 1
    except (TypeError, ValueError):
        return 0


def _source_name(doc) -> str:
    return source_name(doc.metadata.get("source"))


def format_context(docs) -> str:
    blocks = []
    for i, doc in enumerate(docs, 1):
        blocks.append(
            f"[{i}] {_source_name(doc)} 第{_page_number(doc)}页\n"
            f"{doc.page_content.strip()}"
        )
    return "\n\n".join(blocks)


def build_citations(docs):
    citations = []
    for i, doc in enumerate(docs, 1):
        citations.append(
            {
                "index": i,
                "source": _source_name(doc),
                "page": _page_number(doc),
                "category": doc.metadata.get("category", "unknown"),
                "snippet": doc.page_content.strip()[:200],
            }
        )
    return citations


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

#模型回答
def answer_question(question: str):
    """
    返回：
    - answer: 字符串
    - docs: 检索到的 Document 列表（用于显示 sources）
    """
    store = get_store()
    docs = _dedupe_docs(store.similarity_search(question, k=config.TOP_K))

    if not docs:
        return "资料中未找到相关内容。", []

    context = format_context(docs)
    prompt = f"""资料：
{context}

问题：{question}

请根据资料回答，并标注引用编号："""

    response = get_llm().invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    return _content_to_text(response.content), docs
