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
