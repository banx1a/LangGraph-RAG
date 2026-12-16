#!/usr/bin/env python
"""一键初始化 LangGraph RAG 的运行环境。

做三件事：
1. 没有 .env 时从 .env.example 生成模板；
2. 检查 PDF、LLM 配置和本地模型路径；
3. 在 storage/ 下检查索引（Qdrant、父块 SQLite、BM25、manifest），
   不完整时构建，已有则复用。本地与 Docker Compose 共用这一份索引。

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

# 直接执行 scripts/init_project.py 时，sys.path[0] 是 scripts/ 而不是项目根；
# 把项目根加入导入路径，后面的 from app import config 才能工作。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from app.index_health import check_index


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
            "请在 .env 设置 DENSE_MODEL（或 BGE_M3_MODEL_PATH），"
            "或把模型放到项目 models/bge-m3。"
        )

    if config.RERANK_ENABLED:
        rerank_model = Path(config.RERANK_MODEL)
        if not rerank_model.exists():
            print(
                f"警告：找不到重排模型 {rerank_model}，"
                "请在 .env 设置 RERANK_MODEL（或 RERANKER_PATH）；"
                "运行时检索会自动回退到 RRF，也可设置 RERANK_ENABLED=false。"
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
        description="初始化 LangGraph RAG（检查环境、在 storage/ 下构建索引）。"
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="忽略已有索引，重新构建。",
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

    print("\n[1/2] 检查配置、PDF 和模型...")
    try:
        check_llm_config(config)
        pdf_count = check_data_dir(config)
        check_models(config)
    except RuntimeError as exc:
        print(f"检查失败：{exc}")
        return 1
    print(f"  PDF：{pdf_count} 篇")
    print(f"  集合：{config.COLLECTION_NAME_V2}")

    index_kwargs = {
        "qdrant_dir": Path(config.QDRANT_DIR),
        "parent_db": Path(config.PARENT_DB),
        "bm25_corpus": Path(config.BM25_CORPUS),
        "manifest_path": Path(config.INDEX_MANIFEST),
        "collection_name": config.COLLECTION_NAME_V2,
    }

    print("\n[2/2] 检查/构建索引...")
    try:
        checks = check_index(**index_kwargs)
        if args.reindex or not all(checks.values()):
            if args.reindex:
                print("  --reindex：强制重建索引")
            else:
                failed = "、".join(name for name, ok in checks.items() if not ok)
                print(f"  索引不完整（{failed}），开始构建")
            run_ingest()
            checks = check_index(**index_kwargs)
            if not all(checks.values()):
                failed = "、".join(name for name, ok in checks.items() if not ok)
                raise RuntimeError(f"索引命令结束，但检查仍未通过：{failed}")
        else:
            print(f"  复用已有索引：{config.QDRANT_DIR}")
    except RuntimeError as exc:
        print(f"索引失败：{exc}")
        return 1

    if args.start:
        print("\n启动 API（Ctrl+C 停止）...")
        return run_uvicorn()

    print_next_steps()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
