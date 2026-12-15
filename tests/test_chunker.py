from langchain_core.documents import Document

from app import config
from app.chunker import _infer_category, build_parent_child_chunks


def test_infer_category_by_filename_prefix():
    assert _infer_category("09_实验室安全手册.pdf") == "lab_safety"
    assert _infer_category("11_Think_Python_2e.pdf") == "open_book"
    assert _infer_category("99_unknown.pdf") == "unknown"


def test_build_parent_child_chunks_links_children_to_parents():
    long_text = "实验室发生火灾时，首先疏散人员并拨打报警电话。" * 200
    docs = [
        Document(
            page_content=long_text,
            metadata={"source": "09_实验室安全手册.pdf", "page": 7},
        ),
        Document(
            page_content="   \n",
            metadata={"source": "09_实验室安全手册.pdf", "page": 8},
        ),
        Document(
            page_content="短文本",
            metadata={"source": "11_Think_Python_2e.pdf", "page": 0},
        ),
    ]

    parents, children = build_parent_child_chunks(docs)

    long_parents = [
        p for p in parents if p["source"] == "09_实验室安全手册.pdf"
    ]
    assert len(long_parents) >= 2
    assert all(len(p["text"]) <= config.PARENT_CHUNK_SIZE for p in parents)
    assert all(p["category"] == "lab_safety" for p in long_parents)

    parent_by_id = {p["parent_id"]: p for p in parents}
    long_children = [
        c for c in children if c.metadata["source"] == "09_实验室安全手册.pdf"
    ]
    assert long_children
    assert all(
        len(c.page_content) <= config.CHILD_CHUNK_SIZE for c in long_children
    )
    for child in long_children:
        parent_id = child.metadata["parent_id"]
        assert parent_id in parent_by_id
        assert child.page_content in parent_by_id[parent_id]["text"]
        assert child.metadata["chunk_id"].startswith(parent_id + "-c")
        assert child.metadata["page"] == 7

    # 空页不应生成父块或子块
    assert all(p["page"] != 8 for p in parents)
    assert all(c.metadata["page"] != 8 for c in children)

    short = [p for p in parents if p["source"] == "11_Think_Python_2e.pdf"]
    assert len(short) == 1
    assert short[0]["category"] == "open_book"
    assert short[0]["text"] == "短文本"


def test_parent_ids_are_deterministic():
    docs = [
        Document(
            page_content="同一页内容",
            metadata={"source": "01_清华大学本科生学籍管理规定.pdf", "page": 1},
        )
    ]
    first_parents, _ = build_parent_child_chunks(docs)
    second_parents, _ = build_parent_child_chunks(docs)

    assert first_parents[0]["parent_id"] == second_parents[0]["parent_id"]
