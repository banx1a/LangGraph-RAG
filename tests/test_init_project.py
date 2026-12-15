import shutil
import uuid
from pathlib import Path

import pytest

from scripts import init_project


@pytest.fixture
def work_dir():
    """在 tests/ 下准备独立目录；不用 tmp_path，兼容受限的 Windows 环境。"""
    directory = Path(__file__).resolve().parent / f"rag-test-{uuid.uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


def _make_index(base, qdrant_name="qdrant_db", parent_name="parent.sqlite3", bm25_name="bm25.jsonl"):
    qdrant = base / qdrant_name
    collection = qdrant / "collection" / "rag_v2_parent_child_bge_m3"
    collection.mkdir(parents=True)
    (collection / "data.bin").write_text("index")
    (qdrant / "meta.json").write_text("{}")
    (qdrant / ".lock").write_text("")

    parent_db = base / parent_name
    parent_db.write_bytes(b"sqlite")

    bm25 = base / bm25_name
    bm25.write_text("{}\n", encoding="utf-8")
    return qdrant, parent_db, bm25


def test_index_ready_requires_all_three_parts(work_dir):
    qdrant, parent_db, bm25 = _make_index(work_dir)
    assert init_project._index_ready(qdrant, parent_db, bm25)

    bm25.write_text("", encoding="utf-8")
    assert not init_project._index_ready(qdrant, parent_db, bm25)
    bm25.write_text("{}\n", encoding="utf-8")

    (qdrant / "meta.json").unlink()
    assert not init_project._index_ready(qdrant, parent_db, bm25)
    (qdrant / "meta.json").write_text("{}")

    for child in (qdrant / "collection").iterdir():
        for nested in child.iterdir():
            nested.unlink()
        child.rmdir()
    assert not init_project._index_ready(qdrant, parent_db, bm25)


def test_sync_index_copies_without_lock_and_preserves_checkpoints(work_dir):
    source = work_dir / "source"
    qdrant, parent_db, bm25 = _make_index(source)

    storage = work_dir / "storage"
    checkpoints = storage / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "checkpoints.sqlite3").write_bytes(b"keep-me")
    stale_qdrant = storage / "qdrant_db"
    stale_qdrant.mkdir()
    (stale_qdrant / "stale.txt").write_text("old")

    init_project.sync_index_to_storage(qdrant, parent_db, bm25, storage)

    copied_qdrant = storage / "qdrant_db"
    assert (copied_qdrant / "meta.json").is_file()
    assert (
        copied_qdrant
        / "collection"
        / "rag_v2_parent_child_bge_m3"
        / "data.bin"
    ).is_file()
    assert not (copied_qdrant / ".lock").exists()
    assert not (copied_qdrant / "stale.txt").exists()
    assert not (storage / "qdrant_db.tmp").exists()
    assert (storage / "parent_store.sqlite3").read_bytes() == b"sqlite"
    assert (storage / "bm25_corpus.jsonl").read_text(encoding="utf-8") == "{}\n"
    assert (checkpoints / "checkpoints.sqlite3").read_bytes() == b"keep-me"


def test_sync_index_rejects_incomplete_source(work_dir):
    source = work_dir / "source"
    qdrant, parent_db, bm25 = _make_index(source)
    parent_db.unlink()

    with pytest.raises(FileNotFoundError):
        init_project.sync_index_to_storage(
            qdrant,
            parent_db,
            bm25,
            work_dir / "storage",
        )


def test_ensure_env_file_creates_once_and_never_overwrites(work_dir):
    (work_dir / ".env.example").write_text(
        "LLM_MODEL=deepseek-flash\nDEEPSEEK_API_KEY=sk-your-key-here\n",
        encoding="utf-8",
    )

    assert init_project.ensure_env_file(work_dir) is False
    env_file = work_dir / ".env"
    assert env_file.is_file()
    assert "DEEPSEEK_API_KEY=sk-your-key-here" in env_file.read_text(encoding="utf-8")

    env_file.write_text("LLM_MODEL=my-model\n", encoding="utf-8")
    assert init_project.ensure_env_file(work_dir) is True
    assert env_file.read_text(encoding="utf-8") == "LLM_MODEL=my-model\n"
