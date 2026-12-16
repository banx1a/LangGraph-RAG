'''索引健康检查与 manifest 管理。

这里只依赖标准库，不导入 app.config，因此脚本可以在加载 .env 之前使用。
manifest 记录一次成功入库的集合名、向量维度、父块数和子块数；缺失或与
实际数据不一致时，/health 会返回 503，避免继续使用半成品索引。
'''
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BM25_REQUIRED_KEYS = ("chunk_id", "parent_id", "source", "page", "category", "text")


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _read_qdrant_meta(qdrant_dir: Path) -> dict[str, Any] | None:
    meta_path = qdrant_dir / "meta.json"
    if not _is_nonempty_file(meta_path):
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _collection_config(meta: dict[str, Any], collection_name: str) -> dict[str, Any] | None:
    collections = meta.get("collections")
    if not isinstance(collections, dict):
        return None
    collection = collections.get(collection_name)
    return collection if isinstance(collection, dict) else None


def _vector_size(meta: dict[str, Any], collection_name: str) -> int | None:
    collection = _collection_config(meta, collection_name)
    vectors = collection.get("vectors") if collection else None
    if not isinstance(vectors, dict):
        return None
    named = vectors.get("")
    if not isinstance(named, dict):
        named = next((item for item in vectors.values() if isinstance(item, dict)), None)
    if not named:
        return None
    try:
        size = int(named.get("size"))
    except (TypeError, ValueError):
        return None
    return size if size > 0 else None


def _qdrant_ready(qdrant_dir: Path, meta: dict[str, Any], collection_name: str) -> bool:
    if _collection_config(meta, collection_name) is None:
        return False
    collection_dir = qdrant_dir / "collection" / collection_name
    try:
        return any(
            path.is_file() and path.stat().st_size > 0
            for path in collection_dir.rglob("*")
        )
    except OSError:
        return False


def _parent_count(parent_db: Path) -> int | None:
    if not _is_nonempty_file(parent_db):
        return None
    uri = parent_db.resolve().as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
        try:
            row = connection.execute("SELECT COUNT(*) FROM parents").fetchone()
        finally:
            connection.close()
    except (OSError, sqlite3.Error):
        return None
    if not row:
        return None
    count = int(row[0])
    return count if count > 0 else None


def _bm25_count(bm25_corpus: Path) -> int | None:
    if not _is_nonempty_file(bm25_corpus):
        return None
    count = 0
    try:
        with bm25_corpus.open(encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                if count == 0:
                    first = json.loads(line)
                    if not isinstance(first, dict) or any(
                        key not in first for key in BM25_REQUIRED_KEYS
                    ):
                        return None
                count += 1
    except (OSError, ValueError):
        return None
    return count if count > 0 else None


def _read_manifest(manifest_path: Path) -> dict[str, Any] | None:
    if not _is_nonempty_file(manifest_path):
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def check_index(
    qdrant_dir: Path,
    parent_db: Path,
    bm25_corpus: Path,
    manifest_path: Path,
    collection_name: str,
) -> dict[str, bool]:
    qdrant_dir = Path(qdrant_dir)
    meta = _read_qdrant_meta(qdrant_dir)
    vector_size = _vector_size(meta, collection_name) if meta else None
    parent_count = _parent_count(Path(parent_db))
    bm25_count = _bm25_count(Path(bm25_corpus))
    manifest = _read_manifest(Path(manifest_path))

    qdrant_ok = bool(
        meta
        and _collection_config(meta, collection_name) is not None
        and _qdrant_ready(qdrant_dir, meta, collection_name)
    )
    manifest_ok = bool(
        manifest
        and manifest.get("collection") == collection_name
        and vector_size is not None
        and manifest.get("vector_size") == vector_size
        and parent_count is not None
        and bm25_count is not None
        and manifest.get("parent_count") == parent_count
        and manifest.get("child_count") == bm25_count
    )
    return {
        "qdrant": qdrant_ok,
        "parent_db": parent_count is not None,
        "bm25": bm25_count is not None,
        "manifest": manifest_ok,
    }


def read_vector_size(qdrant_dir: Path, collection_name: str) -> int | None:
    meta = _read_qdrant_meta(Path(qdrant_dir))
    return _vector_size(meta, collection_name) if meta else None


def write_manifest(
    manifest_path: Path,
    *,
    collection_name: str,
    embedding_model: str,
    vector_size: int,
    pdf_count: int,
    parent_count: int,
    child_count: int,
) -> None:
    payload = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "collection": collection_name,
        "embedding_model": embedding_model,
        "vector_size": vector_size,
        "pdf_count": pdf_count,
        "parent_count": parent_count,
        "child_count": child_count,
    }
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = manifest_path.with_name(manifest_path.name + ".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(manifest_path)


def remove_manifest(manifest_path: Path) -> None:
    Path(manifest_path).unlink(missing_ok=True)
