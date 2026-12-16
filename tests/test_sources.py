from langchain_core.documents import Document

from app.sources import build_citations, format_context


def test_build_citations_uses_one_based_page_and_truncated_snippet():
    docs = [
        Document(
            page_content="A" * 300,
            metadata={
                "source": r"C:\data\09_实验室安全手册.pdf",
                "page": 9,
                "category": "lab_safety",
            },
        ),
        Document(page_content="B" * 10, metadata={"source": "x.pdf"}),
    ]

    citations = build_citations(docs)

    assert citations[0] == {
        "index": 1,
        "source": "09_实验室安全手册.pdf",
        "page": 10,
        "category": "lab_safety",
        "snippet": "A" * 200,
    }
    assert citations[1]["page"] == 1


def test_format_context_contains_source_and_one_based_page():
    docs = [
        Document(
            page_content="火灾时先疏散人员。",
            metadata={"source": "09_实验室安全手册.pdf", "page": 9},
        )
    ]

    context = format_context(docs)

    assert "[1] 09_实验室安全手册.pdf 第10页" in context
    assert "火灾时先疏散人员。" in context
