from pathlib import Path


def source_name(value) -> str:
    """Return the filename from a Windows or POSIX source path."""
    text = str(value or "unknown").replace("\\", "/")
    return Path(text).name or "unknown"


def page_number(doc) -> int:
    try:
        return int(doc.metadata.get("page", 0)) + 1
    except (TypeError, ValueError):
        return 0


def format_context(docs) -> str:
    blocks = []
    for i, doc in enumerate(docs, 1):
        blocks.append(
            f"[{i}] {source_name(doc.metadata.get('source'))} 第{page_number(doc)}页\n"
            f"{doc.page_content.strip()}"
        )
    return "\n\n".join(blocks)


def build_citations(docs):
    citations = []
    for i, doc in enumerate(docs, 1):
        citations.append(
            {
                "index": i,
                "source": source_name(doc.metadata.get("source")),
                "page": page_number(doc),
                "category": doc.metadata.get("category", "unknown"),
                "snippet": doc.page_content.strip()[:200],
            }
        )
    return citations
