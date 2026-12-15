#!/usr/bin/env python
"""一键初始化 LangGraph RAG 的运行环境。

做四件事：
1. 没有 .env 时从 .env.example 生成模板；
2. 检查 PDF、LLM 配置和本地模型路径；
3. 缺少索引时构建父子块、BM25 和 Qdrant（已有则复用）；
4. 把索引同步到 storage/，供 Docker Compose 挂载。

用法：
    python scripts/init_project.py            # 初始化（不启动服务）
    python scripts/init_project.py --reindex  # 强制重建索引
    python scripts/init_project.py --start    # 初始化后本地启动 API
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIRNAME = "storage"

# 直接执行 scripts/init_project.py 时，sys.path[0] 是 scripts/ 而不是项目根；
# 把项目根加入导入路径，后面的 from app import config 才能工作。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _index_ready(qdrant_dir: Path, parent_db: Path, bm25_corpus: Path) -> bool:
    """Qdrant 本地目录、父块 SQLite、BM25 语料三者齐全才算可用。"""
    if not (_is_nonempty_file(parent_db) and _is_nonempty_file(bm25_corpus)):
        return False
    meta = qdrant_dir / "meta.json"
    collection_dir = qdrant_dir / "collection"
    return (
        _is_nonempty_file(meta)
        and collection_dir.is_dir()
        and any(collection_dir.iterdir())
    )


def ensure_env_file(project_root: Path = ROOT) -> bool:
    """返回 True 表示 .env 已存在；否则创建模板并返回 False。"""
    env_file = project_root / ".env"
    if env_file.exists():
        return True

    template = project_root / ".env.example"
    if not template.exists():
        print(f"找不到 .env 和模板：{env_file} / {template}")
        return False

    shutil.copy2(template, env_file)
    print(f"已从模板创建：{env_file}")
    return False


def _copy_qdrant_dir(source: Path, target: Path) -> None:
    temp = target.with_name(target.name + ".tmp")
    if temp.exists():
        shutil.rmtree(temp)

    # .lock 是 Qdrant 本地模式的进程锁，不能带到新目录里。
    shutil.copytree(
        source,
        temp,
        ignore=shutil.ignore_patterns(".lock"),
    )

    if target.exists():
        shutil.rmtree(target)
    temp.replace(target)


def sync_index_to_storage(
    qdrant_dir: Path,
    parent_db: Path,
    bm25_corpus: Path,
    storage_dir: Path,
) -> None:
    """把项目根目录下的索引复制到 storage/，保留已有 checkpoints。"""
    if not _index_ready(qdrant_dir, parent_db, bm25_corpus):
        raise FileNotFoundError("索引不完整，无法同步到 storage/")

    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)

    _copy_qdrant_dir(Path(qdrant_dir), storage_dir / "qdrant_db")
    shutil.copy2(parent_db, storage_dir / "parent_store.sqlite3")
    shutil.copy2(bm25_corpus, storage_dir / "bm25_corpus.jsonl")
    (storage_dir / "checkpoints").mkdir(exist_ok=True)


def check_llm_config(config) -> None:
    if config.LLM_PROVIDER not in {"deepseek", "ollama"}:
        raise RuntimeError(
            f"LLM_PROVIDER={config.LLM_PROVIDER!r} 不支持，请填 deepseek 或 ollama。"
        )
    if not config.LLM_MODEL:
        raise RuntimeError("LLM_MODEL 为空，请先填写 .env。")
    if config.LLM_PROVIDER == "deepseek":
        key = config.DEEPSEEK_API_KEY or ""
        if not key or "your-key" in key.lower():
            raise RuntimeError("DEEPSEEK_API_KEY 未填写，请编辑 .env 后再运行。")


def check_data_dir(config) -> int:
    pdfs = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise RuntimeError(f"data/ 下没有 PDF：{config.DATA_DIR}")
    return len(pdfs)


def check_models(config) -> None:
    dense_model = Path(config.DENSE_MODEL)
    if not dense_model.exists():
        raise RuntimeError(
            f"找不到嵌入模型：{dense_model}\n"
            "请在 .env 设置 DENSE_MODEL，或修改 app/config.py 的默认路径。"
        )

    if config.RERANK_ENABLED:
        rerank_model = Path(config.RERANK_MODEL)
        if not rerank_model.exists():
            print(
                f"警告：找不到重排模型 {rerank_model}，"
                "运行时检索会自动回退到 RRF；可设置 RERANK_ENABLED=false 关闭重排。"
            )


def run_ingest() -> None:
    print("\n正在构建索引：PDF -> 父子块 -> BM25 -> Qdrant")
    print("BGE-M3 在 CPU 上首次嵌入选页会比较慢，请保持终端运行。")
    result = subprocess.run(
        [sys.executable, "-m", "app.ingest_v2"],
        cwd=ROOT,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("索引构建失败，请查看上面的输出。")


def run_uvicorn() -> int:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--workers",
            "1",
        ],
        cwd=ROOT,
        check=False,
    )
    return result.returncode


def print_next_steps() -> None:
    print("\n初始化完成。下一步：")
    print("  本地启动 API：python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --workers 1")
    print("  Docker 启动：docker compose up -d --build")
    print("  接口文档：http://127.0.0.1:8000/docs")
    print("  注意：Qdrant 本地模式必须保持 --workers 1。")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="初始化 LangGraph RAG（检查环境、构建索引、同步 storage/）。"
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="忽略已有索引，重新构建并同步到 storage/。",
    )
    parser.add_argument(
        "--start",
        action="store_true",
        help="初始化完成后在当前终端启动 FastAPI（uvicorn，workers=1）。",
    )
    args = parser.parse_args(argv)

    print("== LangGraph RAG 一键初始化 ==")
    if not ensure_env_file():
        print("\n请先编辑 .env，填入 DEEPSEEK_API_KEY（或切换为 Ollama），然后重新运行本脚本。")
        return 1

    # 重要：必须在 .env 已存在之后再导入配置，这样新生成的 .env 才会被读取。
    from app import config

    print("\n[1/3] 检查配置、PDF 和模型...")
    try:
        check_llm_config(config)
        pdf_count = check_data_dir(config)
        check_models(config)
    except RuntimeError as exc:
        print(f"检查失败：{exc}")
        return 1
    print(f"  PDF：{pdf_count} 篇")
    print(f"  集合：{config.COLLECTION_NAME_V2}")

    storage_dir = ROOT / STORAGE_DIRNAME
    storage_qdrant = storage_dir / "qdrant_db"
    storage_parent = storage_dir / "parent_store.sqlite3"
    storage_bm25 = storage_dir / "bm25_corpus.jsonl"

    root_qdrant = Path(config.QDRANT_DIR)
    root_parent = Path(config.PARENT_DB)
    root_bm25 = Path(config.BM25_CORPUS)
    source_is_storage = (
        root_qdrant.resolve() == storage_qdrant.resolve()
        and root_parent.resolve() == storage_parent.resolve()
        and root_bm25.resolve() == storage_bm25.resolve()
    )

    root_ready = _index_ready(root_qdrant, root_parent, root_bm25)
    storage_ready = _index_ready(storage_qdrant, storage_parent, storage_bm25)

    print("\n[2/3] 检查/构建索引...")
    ingested = False
    try:
        if args.reindex or not root_ready:
            if args.reindex:
                print("  --reindex：强制重建索引")
            else:
                print("  未发现完整索引，开始构建")
            run_ingest()
            ingested = True
            root_ready = _index_ready(root_qdrant, root_parent, root_bm25)
            if not root_ready:
                raise RuntimeError("索引命令结束，但输出文件不完整。")
            storage_ready = _index_ready(
                storage_qdrant, storage_parent, storage_bm25
            )
        else:
            print(f"  复用已有索引：{root_qdrant}")
    except RuntimeError as exc:
        print(f"索引失败：{exc}")
        return 1

    print("\n[3/3] 同步 Docker 数据目录 storage/ ...")
    try:
        if source_is_storage:
            (storage_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            print("  配置已直接指向 storage/，无需复制")
        elif args.reindex or ingested or not storage_ready:
            sync_index_to_storage(
                root_qdrant,
                root_parent,
                root_bm25,
                storage_dir,
            )
            print(f"  已同步到：{storage_dir}")
        else:
            print(f"  复用已有 storage 索引：{storage_qdrant}")
    except (OSError, shutil.Error) as exc:
        print(f"同步失败：{exc}")
        print("如果 Docker 容器正在使用 storage/，请先执行 docker compose down 再重试。")
        return 1

    if args.start:
        print("\n启动 API（Ctrl+C 停止）...")
        return run_uvicorn()

    print_next_steps()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
