import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.sources import source_name


SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

PARENT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=config.PARENT_CHUNK_SIZE,
    chunk_overlap=config.PARENT_CHUNK_OVERLAP,
    separators=SEPARATORS,
)

CHILD_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=config.CHILD_CHUNK_SIZE,
    chunk_overlap=config.CHILD_CHUNK_OVERLAP,
    separators=SEPARATORS,
)

CATEGORY_BY_PREFIX = {
    "01": "campus",
    "03": "campus",
    "09": "lab_safety",
    "11": "open_book",
    "16": "standard",
}


def _infer_category(filename: str) -> str:
    return CATEGORY_BY_PREFIX.get(filename[:2], "unknown")


def _parent_id(source: str, page: int, index: int) -> str:
    raw = f"{source}|{page}|{index}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def build_parent_child_chunks(docs):
    parents = []
    children = []

    for doc in docs:
        text = doc.page_content.strip()
        if not text:
            continue

        source = source_name(doc.metadata.get("source"))
        page = int(doc.metadata.get("page", 0))
        category = _infer_category(source)

        if len(text) <= config.PARENT_CHUNK_SIZE:
            parent_texts = [text]
        else:
            parent_texts = PARENT_SPLITTER.split_text(text)

        for p_idx, parent_text in enumerate(parent_texts):
            parent_id = _parent_id(source, page, p_idx)

            parents.append(
                {
                    "parent_id": parent_id,
                    "source": source,
                    "page": page,
                    "category": category,
                    "text": parent_text,
                }
            )

            for c_idx, child_text in enumerate(
                CHILD_SPLITTER.split_text(parent_text)
            ):
                children.append(
                    Document(
                        page_content=child_text,
                        metadata={
                            "chunk_id": f"{parent_id}-c{c_idx:03d}",
                            "parent_id": parent_id,
                            "source": source,
                            "page": page,
                            "category": category,
                            "chunk_index": c_idx,
                        },
                    )
                )

    return parents, children
