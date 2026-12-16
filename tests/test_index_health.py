import json
import shutil
import sqlite3
import uuid
from pathlib import Path

import pytest

from app import index_health

COLLECTION = "rag_v2_parent_child_bge_m3"


@pytest.fixture
def work_dir():
    directory = Path(__file__).resolve().parent / f"rag-test-{uuid.uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


def _make_index(base):
    qdrant = base / "qdrant_db"
    collection = qdrant / "collection" / COLLECTION
    collection.mkdir(parents=True)
    (collection / "storage.sqlite").write_bytes(b"data")
    meta = {"collections": {COLLECTION: {"vectors": {"": {"size": 1024}}}}}
    (qdrant / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    parent_db = base / "parent_store.sqlite3"
    connection = sqlite3.connect(parent_db)
    try:
        connection.execute(
            "CREATE TABLE parents (parent_id TEXT PRIMARY KEY, source TEXT, page INTEGER, "
            "category TEXT, text TEXT)"
        )
        connection.execute(
            "INSERT INTO parents VALUES ('p1', 'a.pdf', 0, 'cat', 'text')"
        )
        connection.commit()
    finally:
        connection.close()

    bm25 = base / "bm25_corpus.jsonl"
    rows = [
        {
            "chunk_id": "p1-c001",
            "parent_id": "p1",
            "source": "a.pdf",
            "page": 0,
            "category": "cat",
            "text": "hello",
        },
        {
            "chunk_id": "p1-c002",
            "parent_id": "p1",
            "source": "a.pdf",
            "page": 0,
            "category": "cat",
            "text": "world",
        },
    ]
    bm25.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    manifest = base / "index_manifest.json"
    index_health.write_manifest(
        manifest,
        collection_name=COLLECTION,
        embedding_model="test-model",
        vector_size=1024,
        pdf_count=1,
        parent_count=1,
        child_count=2,
    )
    return {
        "qdrant_dir": qdrant,
        "parent_db": parent_db,
        "bm25_corpus": bm25,
        "manifest_path": manifest,
        "collection_name": COLLECTION,
    }


def test_complete_index_passes_all_checks(work_dir):
    paths = _make_index(work_dir)

    assert index_health.check_index(**paths) == {
        "qdrant": True,
        "parent_db": True,
        "bm25": True,
        "manifest": True,
    }


def test_missing_manifest_fails_only_manifest_check(work_dir):
    paths = _make_index(work_dir)
    paths["manifest_path"].unlink()

    checks = index_health.check_index(**paths)

    assert checks == {
        "qdrant": True,
        "parent_db": True,
        "bm25": True,
        "manifest": False,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"vector_size": 768, "parent_count": 1, "child_count": 2},
        {"vector_size": 1024, "parent_count": 2, "child_count": 2},
        {"vector_size": 1024, "parent_count": 1, "child_count": 3},
    ],
)
def test_manifest_mismatch_marks_only_manifest_false(work_dir, overrides):
    paths = _make_index(work_dir)
    index_health.write_manifest(
        paths["manifest_path"],
        collection_name=COLLECTION,
        embedding_model="test-model",
        pdf_count=1,
        **overrides,
    )

    checks = index_health.check_index(**paths)

    assert checks == {
        "qdrant": True,
        "parent_db": True,
        "bm25": True,
        "manifest": False,
    }


def test_missing_qdrant_collection_is_unhealthy(work_dir):
    paths = _make_index(work_dir)
    shutil.rmtree(paths["qdrant_dir"] / "collection" / COLLECTION)

    checks = index_health.check_index(**paths)

    assert checks["qdrant"] is False
    assert not all(checks.values())


def test_empty_bm25_is_unhealthy(work_dir):
    paths = _make_index(work_dir)
    paths["bm25_corpus"].write_text("", encoding="utf-8")
    checks = index_health.check_index(**paths)
    assert checks["bm25"] is False
    assert checks["manifest"] is False


def test_broken_parent_db_is_unhealthy(work_dir):
    paths = _make_index(work_dir)
    paths["parent_db"].unlink()

    checks = index_health.check_index(**paths)

    assert checks["parent_db"] is False
    assert checks["manifest"] is False


def test_write_manifest_records_metadata_and_can_be_removed(work_dir):
    paths = _make_index(work_dir)

    data = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    assert data["collection"] == COLLECTION
    assert data["embedding_model"] == "test-model"
    assert data["vector_size"] == 1024
    assert data["pdf_count"] == 1
    assert data["parent_count"] == 1
    assert data["child_count"] == 2
    assert data["built_at"].endswith("Z")
    assert not paths["manifest_path"].with_name("index_manifest.json.tmp").exists()
    assert index_health.read_vector_size(paths["qdrant_dir"], COLLECTION) == 1024

    index_health.remove_manifest(paths["manifest_path"])

    assert not paths["manifest_path"].exists()
