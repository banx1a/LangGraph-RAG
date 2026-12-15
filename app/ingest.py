from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.sources import source_name
from app.store import get_embeddings


CATEGORY_BY_PREFIX = {
    "01": "campus",
    "03": "campus",
    "09": "lab_safety",
    "11": "open_book",
    "16": "standard",
}


def infer_category(filename: str) -> str:
    return CATEGORY_BY_PREFIX.get(filename[:2], "unknown")


def load_documents():
    pdfs = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"没有找到 PDF，请放到：{config.DATA_DIR}")

    docs = []
    for pdf in pdfs:
        print(f"加载：{pdf.name}")
        docs.extend(PyPDFLoader(str(pdf)).load())
    return docs


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    for i, chunk in enumerate(chunks):
        source = source_name(chunk.metadata.get("source"))
        chunk.metadata["source"] = source
        chunk.metadata["chunk_id"] = f"{Path(source).stem}-{i:05d}"
        chunk.metadata["category"] = infer_category(source)

    return chunks


def main():
    docs = load_documents()
    chunks = split_documents(docs)

    non_empty_docs = [d for d in docs if d.page_content.strip()]
    empty_count = len(docs) - len(non_empty_docs)

    print(f"PDF：{len({d.metadata.get('source') for d in docs})} 篇")
    print(f"页数：{len(docs)}，其中空文本页：{empty_count}")
    print(f"chunk：{len(chunks)}")

    if not chunks:
        raise RuntimeError(
            "没有生成任何 chunk。PDF 可能是扫描版，需要先做 OCR。"
        )

    print("正在加载 BGE-M3 并写入 Qdrant，第一次会慢一些...")
    # 注意：langchain-qdrant 1.2 的 from_documents 不支持 client=...
    # 本地模式要用 path=...，force_recreate=True 会自动重建 collection。
    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        path=str(config.QDRANT_DIR),
        collection_name=config.COLLECTION_NAME,
        force_recreate=True,
    )

    print(f"索引完成：{config.COLLECTION_NAME}")
    print(f"向量维度：{config.EMBEDDING_DIM}")


if __name__ == "__main__":
    main()
