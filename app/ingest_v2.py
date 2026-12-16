import json
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_qdrant import QdrantVectorStore

from app import config
from app.chunker import build_parent_child_chunks
from app.index_health import read_vector_size, remove_manifest, write_manifest
from app.parent_store import clear_parents, save_parents
from app.store import get_embeddings


def main():
    pdfs = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"没有 PDF：{config.DATA_DIR}")

    docs = []
    for pdf in pdfs:
        print(f"加载：{pdf.name}")
        docs.extend(PyPDFLoader(str(pdf)).load())

    parents, children = build_parent_child_chunks(docs)

    print(f"父块：{len(parents)}")
    print(f"子块：{len(children)}")

    config.PARENT_DB.parent.mkdir(parents=True, exist_ok=True)
    config.BM25_CORPUS.parent.mkdir(parents=True, exist_ok=True)
    config.QDRANT_DIR.mkdir(parents=True, exist_ok=True)
    # 从这里开始会覆盖旧索引；先删除 manifest，失败时 /health 不会误报可用。
    remove_manifest(config.INDEX_MANIFEST)

    clear_parents()
    save_parents(parents)

    with open(config.BM25_CORPUS, "w", encoding="utf-8") as f:
        for doc in children:
            row = {
                "chunk_id": doc.metadata["chunk_id"],
                "parent_id": doc.metadata["parent_id"],
                "source": doc.metadata["source"],
                "page": doc.metadata["page"],
                "category": doc.metadata["category"],
                "text": doc.page_content,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("正在写入 Qdrant v2，第一次会比较慢...")
    QdrantVectorStore.from_documents(
        documents=children,
        embedding=get_embeddings(),
        path=str(config.QDRANT_DIR),
        collection_name=config.COLLECTION_NAME_V2,
        force_recreate=True,
    )

    vector_size = read_vector_size(config.QDRANT_DIR, config.COLLECTION_NAME_V2)
    if vector_size is None:
        raise RuntimeError("Qdrant 索引已写入，但无法读取向量维度，manifest 未生成。")
    write_manifest(
        config.INDEX_MANIFEST,
        collection_name=config.COLLECTION_NAME_V2,
        embedding_model=config.DENSE_MODEL,
        vector_size=vector_size,
        pdf_count=len(pdfs),
        parent_count=len(parents),
        child_count=len(children),
    )

    print(f"v2 索引完成：{config.COLLECTION_NAME_V2}")


if __name__ == "__main__":
    main()
