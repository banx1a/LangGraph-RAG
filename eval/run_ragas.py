"""v4 RAGAS 评测：先缓存 RAG 回答，再用 LLM 裁判重打分。

运行前需要安装 ragas（见 requirements-eval.txt）。
它不会进入 API 镜像或 CI；只在本地的评测虚拟环境中运行。
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import importlib.metadata as importlib_metadata
import json
import math
import os
import subprocess
import sys
import time
import uuid
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
SAMPLES_PATH = ROOT / "eval" / "ragas_samples.jsonl"
EVAL_CHECKPOINT_DB = ROOT / "eval" / "ragas_checkpoints.sqlite3"
REPORT_JSON = ROOT / "eval" / "reports" / "ragas.json"
REPORT_MD = ROOT / "docs" / "eval" / "v4_ragas.md"

JUDGE_MODEL_DEFAULT = "deepseek-chat"
REFUSAL_PHRASES = (
    "资料中未找到",
    "未找到相关内容",
    "没有找到",
    "无法回答",
    "无法确定",
    "没有相关信息",
    "未提及",
    "无法从资料",
)
SCORE_FIELDS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision_with_reference",
    "context_recall",
)
METRIC_LABELS = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "AnswerRelevancy（ResponseRelevancy）",
    "context_precision_with_reference": "ContextPrecisionWithReference",
    "context_recall": "ContextRecall",
}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Run RAGAS evaluation on the v4 LangGraph RAG pipeline."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="只生成和评测前 N 道可回答题（0=全部）；N>0 时跳过无答案题",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="忽略 eval/ragas_samples.jsonl 缓存，重新调用 RAG 生成所选题目",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="不调用 RAG，只对缓存样本重新运行 RAGAS 裁判",
    )
    parser.add_argument(
        "--judge-model",
        default=os.getenv("RAGAS_JUDGE_MODEL", JUDGE_MODEL_DEFAULT),
        help="RAGAS 裁判模型（DeepSeek 的 OpenAI 兼容接口）",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="生成回答时关闭 rerank（仅用于省内存或排错；报告会记录）",
    )
    return parser.parse_args(argv)


def load_questions() -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def select_questions(questions, limit):
    answerable = [q for q in questions if q.get("answerable")]
    unanswerable = [q for q in questions if not q.get("answerable")]
    total_answerable = len(answerable)
    if limit and limit > 0:
        answerable = answerable[:limit]
        unanswerable = []
    return answerable, unanswerable, total_answerable


def load_samples() -> dict[str, dict[str, Any]]:
    if not SAMPLES_PATH.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with SAMPLES_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("id"):
                rows[row["id"]] = row
    return rows


def _write_samples(rows: dict[str, dict[str, Any]], questions) -> None:
    SAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered = [rows[q["id"]] for q in questions if q["id"] in rows]
    tmp_path = SAMPLES_PATH.with_name(SAMPLES_PATH.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in ordered:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, SAMPLES_PATH)


def _generation_config(config) -> dict[str, Any]:
    return {
        "answer_model": config.LLM_MODEL,
        "answer_provider": config.LLM_PROVIDER,
        "embedding_model": config.DENSE_MODEL,
        "collection_name": config.COLLECTION_NAME_V2,
        "rerank_enabled": bool(config.RERANK_ENABLED),
        "dense_top_k": config.DENSE_TOP_K,
        "bm25_top_k": config.BM25_TOP_K,
        "fusion_top_k": config.FUSION_TOP_K,
        "rrf_k": config.RRF_K,
        "rerank_top_k": config.RERANK_TOP_K,
    }


def _cache_valid(row, question, signature) -> bool:
    if not isinstance(row, dict):
        return False
    return (
        row.get("question") == question.get("question")
        and row.get("reference_answer") == question.get("reference_answer")
        and bool(row.get("answerable")) == bool(question.get("answerable"))
        and row.get("generation_config") == signature
    )


def _is_refusal(answer: str, trace) -> bool:
    nodes = {
        step.get("node")
        for step in (trace or [])
        if isinstance(step, dict)
    }
    if "no_answer" in nodes:
        return True
    text = answer or ""
    return any(phrase in text for phrase in REFUSAL_PHRASES)


def _new_sample(question, answer, docs, state, latency_ms, thread_id, signature):
    trace = state.get("trace") or []
    contexts = [getattr(doc, "page_content", "") for doc in docs]
    context_meta = []
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        context_meta.append({
            "source": meta.get("source"),
            "page": meta.get("page"),
            "parent_id": meta.get("parent_id"),
        })
    return {
        "id": question["id"],
        "type": question.get("type", ""),
        "answerable": bool(question.get("answerable")),
        "question": question["question"],
        "reference_answer": question.get("reference_answer", ""),
        "route": state.get("route", ""),
        "route_reason": state.get("route_reason", ""),
        "query": state.get("query", ""),
        "retry_count": state.get("retry_count", 0),
        "answer": answer or "",
        "retrieved_contexts": contexts,
        "context_meta": context_meta,
        "trace": trace,
        "refused": _is_refusal(answer or "", trace),
        "latency_ms": round(latency_ms, 1),
        "thread_id": thread_id,
        "generated_at": _now(),
        "generation_config": signature,
    }


def generate_samples(selected, all_questions, existing, signature, regenerate):
    from app.graph import ask
    from app.reranker import get_reranker
    from app.store import close_store

    rows = dict(existing)
    try:
        for idx, question in enumerate(selected, 1):
            old = existing.get(question["id"])
            if not regenerate and _cache_valid(old, question, signature):
                rows[question["id"]] = old
                print(
                    f"[{idx}/{len(selected)}] {question['id']} reuse cached sample",
                    flush=True,
                )
                continue

            thread_id = f"ragas-{uuid.uuid4().hex[:12]}-{question['id']}"
            started = time.perf_counter()
            answer, docs, state = ask(question["question"], thread_id=thread_id)
            latency_ms = (time.perf_counter() - started) * 1000
            row = _new_sample(
                question,
                answer,
                docs,
                state,
                latency_ms,
                thread_id,
                signature,
            )
            rows[question["id"]] = row
            print(
                f"[{idx}/{len(selected)}] {question['id']} generated "
                f"route={row['route']} contexts={len(row['retrieved_contexts'])} "
                f"latency={row['latency_ms']:.0f}ms",
                flush=True,
            )
            _write_samples(rows, all_questions)

        _write_samples(rows, all_questions)
        return rows
    finally:
        try:
            close_store()
        except Exception:
            pass
        try:
            get_reranker.cache_clear()
        except Exception:
            pass
        gc.collect()


def _safe_error(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    try:
        from app.observability import redact

        text = redact(text)
    except Exception:
        pass
    return text[:500]


def _metric_value(result):
    value = getattr(result, "value", None)
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _make_embedding_adapter():
    from ragas.embeddings.base import BaseRagasEmbedding

    from app.store import get_embeddings

    class LocalEmbeddingAdapter(BaseRagasEmbedding):
        """让 RAGAS 复用项目已经加载的本地 BGE-M3，避免重复占内存。"""

        def __init__(self, embeddings):
            super().__init__()
            self._embeddings = embeddings

        def embed_text(self, text: str, **kwargs):
            return [float(x) for x in self._embeddings.embed_query(text)]

        async def aembed_text(self, text: str, **kwargs):
            return await asyncio.to_thread(self.embed_text, text)

        def embed_texts(self, texts, **kwargs):
            rows = self._embeddings.embed_documents(list(texts))
            return [[float(x) for x in row] for row in rows]

        async def aembed_texts(self, texts, **kwargs):
            return await asyncio.to_thread(self.embed_texts, texts)

    return LocalEmbeddingAdapter(get_embeddings())


async def _score_one(sample, metrics):
    question = sample["question"]
    answer = sample["answer"]
    contexts = sample["retrieved_contexts"]
    reference = sample["reference_answer"]

    async def call(key, coro):
        try:
            result = await coro
            return key, _metric_value(result), None
        except Exception as exc:
            return key, None, _safe_error(exc)

    tasks = [
        call(
            "faithfulness",
            metrics["faithfulness"].ascore(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            ),
        ),
        call(
            "answer_relevancy",
            metrics["answer_relevancy"].ascore(
                user_input=question,
                response=answer,
            ),
        ),
        call(
            "context_precision_with_reference",
            metrics["context_precision_with_reference"].ascore(
                user_input=question,
                reference=reference,
                retrieved_contexts=contexts,
            ),
        ),
        call(
            "context_recall",
            metrics["context_recall"].ascore(
                user_input=question,
                reference=reference,
                retrieved_contexts=contexts,
            ),
        ),
    ]
    results = await asyncio.gather(*tasks)
    scores: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for key, value, error in results:
        scores[key] = value
        if error:
            errors[key] = error
    return scores, errors


def score_answerable(samples, judge_model, judge_base_url, judge_api_key):
    from openai import OpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    if not judge_api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY 为空，无法创建 RAGAS 裁判。请在 .env 中配置。"
        )

    client = OpenAI(
        api_key=judge_api_key,
        base_url=judge_base_url,
        timeout=180,
        max_retries=2,
    )
    judge = llm_factory(judge_model, client=client, temperature=0)
    embedding = _make_embedding_adapter()
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(
            llm=judge,
            embeddings=embedding,
        ),
        "context_precision_with_reference": ContextPrecisionWithReference(
            llm=judge,
        ),
        "context_recall": ContextRecall(llm=judge),
    }

    async def run():
        results: dict[str, dict[str, Any]] = {}
        for idx, sample in enumerate(samples, 1):
            scores, errors = await _score_one(sample, metrics)
            results[sample["id"]] = {"scores": scores, "errors": errors}
            rendered = " ".join(
                f"{key}={value:.3f}" if value is not None else f"{key}=NA"
                for key, value in scores.items()
            )
            print(
                f"[score {idx}/{len(samples)}] {sample['id']} {rendered}",
                flush=True,
            )
            for key, error in errors.items():
                print(f"  {key}: {error}", flush=True)
        return results

    return asyncio.run(run())


def _percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(p * (len(ordered) - 1)))
    return round(ordered[index], 1)


def _latency_summary(rows):
    latencies = [
        row["latency_ms"]
        for row in rows
        if isinstance(row.get("latency_ms"), (int, float))
    ]
    return {
        "n": len(latencies),
        "p50_ms": _percentile(latencies, 0.50),
        "p95_ms": _percentile(latencies, 0.95),
    }


def _context_summaries(sample, limit=220):
    contexts = sample.get("retrieved_contexts") or []
    metas = sample.get("context_meta") or []
    summaries = []
    for idx, context in enumerate(contexts):
        meta = metas[idx] if idx < len(metas) else {}
        excerpt = " ".join((context or "").split())[:limit].rstrip()
        summaries.append({
            "source": meta.get("source"),
            "page": meta.get("page"),
            "excerpt": excerpt,
        })
    return summaries


def _per_question(sample, scoring):
    item = scoring.get(sample["id"], {})
    sources = []
    for meta in sample.get("context_meta") or []:
        label = f"{meta.get('source') or 'unknown'}#p{meta.get('page')}"
        if label not in sources:
            sources.append(label)
    return {
        "id": sample["id"],
        "type": sample.get("type", ""),
        "question": sample["question"],
        "reference_answer": sample.get("reference_answer", ""),
        "answer": sample.get("answer", ""),
        "scores": item.get("scores", {}),
        "errors": item.get("errors", {}),
        "route": sample.get("route", ""),
        "query": sample.get("query", ""),
        "retry_count": sample.get("retry_count", 0),
        "refused": bool(sample.get("refused")),
        "latency_ms": sample.get("latency_ms"),
        "context_count": len(sample.get("retrieved_contexts") or []),
        "context_sources": sources,
        "context_summaries": _context_summaries(sample),
    }


def _metric_summary(per_question):
    """只对非 null 的 RAGAS 分数求均值；拒答和失败样本不补 0。"""
    summary = {}
    for key in SCORE_FIELDS:
        values = []
        failed = 0
        for row in per_question:
            value = row["scores"].get(key)
            if value is not None:
                values.append(value)
            if key in row["errors"]:
                failed += 1
        mean = round(sum(values) / len(values), 4) if values else None
        summary[key] = {
            "label": METRIC_LABELS[key],
            "mean": mean,
            "valid": len(values),
            "missing": len(per_question) - len(values),
            "failed": failed,
        }
    return summary


def _route_distribution(rows):
    counts = Counter((row.get("route") or "unknown") for row in rows)
    return dict(sorted(counts.items()))


def _unanswerable_summary(rows):
    if not rows:
        return {
            "n": 0,
            "refused": 0,
            "refusal_rate": None,
            "criterion": "trace 含 no_answer 节点，或回答包含拒答短语",
            "note": "本次未选择/未生成无答案题（--limit > 0 时跳过）",
            "questions": [],
        }
    refused = sum(1 for row in rows if row.get("refused"))
    return {
        "n": len(rows),
        "refused": refused,
        "refusal_rate": round(refused / len(rows), 4),
        "criterion": "trace 含 no_answer 节点，或回答包含拒答短语",
        "questions": [
            {
                "id": row["id"],
                "question": row["question"],
                "route": row.get("route", ""),
                "refused": bool(row.get("refused")),
                "answer_preview": " ".join((row.get("answer") or "").split())[:160],
            }
            for row in rows
        ],
    }


def _answerable_refusal_summary(per_question):
    if not per_question:
        return {
            "n": 0,
            "refused": 0,
            "false_refusal_rate": None,
            "criterion": "trace 含 no_answer 节点，或回答包含拒答短语",
            "refused_ids": [],
        }
    refused_rows = [row for row in per_question if row.get("refused")]
    return {
        "n": len(per_question),
        "refused": len(refused_rows),
        "false_refusal_rate": round(len(refused_rows) / len(per_question), 4),
        "criterion": "trace 含 no_answer 节点，或回答包含拒答短语",
        "refused_ids": [row["id"] for row in refused_rows],
    }


def _git_commit_fallback():
    git_dir = ROOT / ".git"
    if not git_dir.is_dir():
        return "unknown"
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head[5:].strip()
            ref_file = git_dir / ref
            if ref_file.exists():
                sha = ref_file.read_text(encoding="utf-8").strip()
                return sha[:7] if sha else "unknown"
            packed = git_dir / "packed-refs"
            if packed.exists():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref:
                        return parts[0][:7]
            return "unknown"
        return head[:7] if head else "unknown"
    except OSError:
        return "unknown"


def _git_commit():
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return _git_commit_fallback()
    commit = completed.stdout.strip()
    return commit if completed.returncode == 0 and commit else _git_commit_fallback()


def _fmt_score(value):
    return "N/A" if value is None else f"{value:.4f}"


def _table_cell(value):
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def build_report(
    questions,
    answerable,
    unanswerable,
    answerable_rows,
    unanswerable_rows,
    scoring,
    generation_config,
    ragas_version,
    judge_model,
    limit,
    score_only,
):
    per_question = [_per_question(row, scoring) for row in answerable_rows]
    low_score_cases = {}
    for key in ("faithfulness", "context_recall"):
        candidates = [
            row for row in per_question if row["scores"].get(key) is not None
        ]
        low_score_cases[key] = (
            min(candidates, key=lambda row: row["scores"][key])
            if candidates
            else None
        )

    return {
        "meta": {
            "generated_at": _now(),
            "git_commit": _git_commit(),
            "ragas_version": ragas_version,
            "judge_model": judge_model,
            "judge_temperature": 0,
            "embedding_model": generation_config.get("embedding_model"),
            "generation_config": generation_config,
            "n_questions_total": len(questions),
            "n_answerable_total": sum(1 for q in questions if q.get("answerable")),
            "n_answerable_selected": len(answerable),
            "n_unanswerable_selected": len(unanswerable),
            "limit": limit,
            "score_only": bool(score_only),
            "note": (
                "retrieved_contexts 使用完整父块 page_content（未截断）；"
                "RAGAS 四项指标只对有效样本求均值，拒答不补 0；"
                "latency_ms 只统计 RAG 回答阶段，不含 RAGAS 裁判耗时；"
                "PDF 页码为 metadata 中的 0-based 页码"
            ),
        },
        "metrics": _metric_summary(per_question),
        "route_distribution": {
            "answerable": _route_distribution(answerable_rows),
            "unanswerable": _route_distribution(unanswerable_rows),
        },
        "latency_ms": {
            "answerable": _latency_summary(answerable_rows),
            "unanswerable": _latency_summary(unanswerable_rows),
        },
        "unanswerable": _unanswerable_summary(unanswerable_rows),
        "answerable_refusal": _answerable_refusal_summary(per_question),
        "low_score_cases": low_score_cases,
        "per_question": per_question,
    }


def render_markdown(report):
    meta = report["meta"]
    generation = meta["generation_config"]
    lines = [
        "# v4 RAGAS 评测报告",
        "",
        "> 本文件由 eval/run_ragas.py 生成；完整逐题回答与完整上下文在运行产物 eval/ragas_samples.jsonl（已 gitignore）中。",
        "",
        "## 运行配置",
        "",
        f"- 生成时间：{meta['generated_at']}",
        f"- Git commit：{meta['git_commit']}",
        f"- RAGAS 版本：{meta['ragas_version']}",
        f"- 裁判模型：{meta['judge_model']}（temperature={meta['judge_temperature']}）",
        f"- Embedding 模型：{meta['embedding_model']}",
        f"- 回答模型：{generation.get('answer_model')}；collection：{generation.get('collection_name')}；rerank_enabled：{generation.get('rerank_enabled')}",
        f"- 题目选择：可回答 {meta['n_answerable_selected']}/{meta['n_answerable_total']}，无答案 {meta['n_unanswerable_selected']}；limit={meta['limit']}；score_only={meta['score_only']}",
        f"- 说明：{meta['note']}",
        "",
        "## 指标结果",
        "",
        "| 指标 | 均值 | 有效样本 | 缺失/NaN | 失败 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in SCORE_FIELDS:
        item = report["metrics"][key]
        lines.append(
            f"| {item['label']} ({key}) | {_fmt_score(item['mean'])} | "
            f"{item['valid']} | {item['missing']} | {item['failed']} |"
        )
    lines += [
        "",
        "> 失败样本同时计入缺失/NaN；均值只对有效样本计算。",
        "",
        "## 路由分布",
        "",
        "| 题目集合 | route | 数量 |",
        "|---|---|---:|",
    ]
    for subset in ("answerable", "unanswerable"):
        for route, count in report["route_distribution"][subset].items():
            lines.append(f"| {subset} | {route} | {count} |")
    answerable_refusal = report.get("answerable_refusal")
    if answerable_refusal:
        refused_ids = ", ".join(answerable_refusal.get("refused_ids") or [])
        lines += [
            "",
            "## 可回答题误拒答",
            "",
            f"- 样本数：{answerable_refusal['n']}；误拒答数：{answerable_refusal['refused']}；误拒答率：{_fmt_score(answerable_refusal['false_refusal_rate'])}",
            f"- 判据：{answerable_refusal['criterion']}",
            f"- 误拒答 ID：{refused_ids or '无'}",
        ]
    lines += [
        "",
        "## 无答案题拒答率",
        "",
        f"- 样本数：{report['unanswerable']['n']}",
        f"- 拒答数：{report['unanswerable']['refused']}",
        f"- 拒答率：{_fmt_score(report['unanswerable']['refusal_rate'])}",
        f"- 自定义判据：{report['unanswerable']['criterion']}",
        "",
    ]
    if report["unanswerable"].get("note"):
        lines += [f"- 备注：{report['unanswerable']['note']}", ""]
    if report["unanswerable"]["questions"]:
        lines += [
            "| id | route | refused | answer 摘要 |",
            "|---|---|---:|---|",
        ]
        for item in report["unanswerable"]["questions"]:
            lines.append(
                f"| {item['id']} | {item['route']} | {item['refused']} | "
                f"{_table_cell(item['answer_preview'])} |"
            )
        lines.append("")
    lines += [
        "## 延迟（不含 RAGAS 裁判）",
        "",
        f"- 可回答题：n={report['latency_ms']['answerable']['n']}，P50={report['latency_ms']['answerable']['p50_ms']} ms，P95={report['latency_ms']['answerable']['p95_ms']} ms",
        f"- 无答案题：n={report['latency_ms']['unanswerable']['n']}，P50={report['latency_ms']['unanswerable']['p50_ms']} ms，P95={report['latency_ms']['unanswerable']['p95_ms']} ms",
        "",
        "## 低分案例",
        "",
    ]
    for key, title in (
        ("faithfulness", "最低 Faithfulness"),
        ("context_recall", "最低 Context Recall"),
    ):
        case = report["low_score_cases"].get(key)
        if not case:
            lines += [f"### {title}", "", "无有效分数。", ""]
            continue
        lines += [
            f"### {title}：{case['id']}",
            "",
            f"**问题**：{case['question']}",
            "",
            f"**参考答案**：{case['reference_answer']}",
            "",
            "**模型回答**：",
            "",
            "~~~text",
            case["answer"],
            "~~~",
            "",
            "- 指标：" + "；".join(
                f"{metric_key}={_fmt_score(case['scores'].get(metric_key))}"
                for metric_key in SCORE_FIELDS
            ),
            f"- route：{case['route']}；query：{case['query']}；retry_count={case['retry_count']}",
            "- 检索上下文摘要：",
        ]
        if case["context_summaries"]:
            for idx, summary in enumerate(case["context_summaries"], 1):
                lines.append(
                    f"  {idx}. {summary['source']} 第{summary['page']}页：{summary['excerpt']}"
                )
        else:
            lines.append("  （无检索上下文）")
        lines.append("")
    rerank_suffix = "" if generation.get("rerank_enabled") else " --no-rerank"
    run_prefix = "& '.venv-eval\\Scripts\\python.exe' 'eval\\run_ragas.py'"
    full_command = run_prefix + rerank_suffix
    lines += [
        "## 复现命令",
        "",
        "~~~powershell",
        "# 前提：基础解释器已安装 requirements.txt，评测虚拟环境已安装 requirements-eval.txt",
        run_prefix + " --limit 3 --no-rerank",
        full_command,
        run_prefix + " --score-only" + rerank_suffix,
        "~~~",
        "",
        "## 局限性",
        "",
        "- RAGAS 使用 LLM 作为裁判，单次结果会有模型随机性与 API 波动；这里记录的是单次运行的观测，不是统计显著性结论。",
        "- 评测集只有 40 题（35 可答 + 5 无答案）和 5 篇 PDF，样本量小，适合做项目内回归和案例诊断，不宜外推到所有中文文档。",
        "- 5 道无答案题不参与 RAGAS 指标，只用自定义拒答判据统计拒答率；该判据不是 RAGAS 官方指标。",
        "- 可回答题被拒答时不会按 0 分补入均值：四项 RAGAS 指标只对实际返回的非 null 分数求均值，拒答样本可能仍被裁判判为忠实于上下文（如 faithfulness=1.0）。因此必须结合「可回答题误拒答」和各项有效样本数阅读，不能把缺失样本从均值中排除后仍按全量题数解读。",
        "- 延迟只统计 RAG 回答阶段（CPU 本地模型 + rerank 配置会影响结果），不含 RAGAS 裁判调用。",
        "- 检索上下文取完整父块文本，长上下文可能影响裁判的判断；不同题面的上下文长度也不一致。",
        "- 自动报告的低分案例用于定位线索，需要结合完整回答和上下文人工复核原因。",
    ]
    if not generation.get("rerank_enabled"):
        lines.append(
            "- 本次运行关闭了 rerank（--no-rerank），与 Docker 生产默认配置不同；内存耗尽风险来自同时加载 BGE-M3 与 reranker。"
        )
    return "\n".join(lines) + "\n"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = parse_args()
    if args.no_rerank:
        os.environ["RERANK_ENABLED"] = "false"
    os.environ["CHECKPOINT_DB"] = str(EVAL_CHECKPOINT_DB)

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    try:
        ragas_version = importlib_metadata.version("ragas")
    except importlib_metadata.PackageNotFoundError:
        raise SystemExit(
            "当前解释器未安装 ragas。请先按 requirements-eval.txt 创建评测环境："
            "\\n  .venv-eval/Scripts/python.exe -m pip install -r requirements-eval.txt"
        )

    from app import config

    if not config.DEEPSEEK_API_KEY:
        raise SystemExit("DEEPSEEK_API_KEY 为空；RAGAS 裁判需要 DeepSeek API Key。")

    questions = load_questions()
    answerable, unanswerable, total_answerable = select_questions(
        questions, args.limit
    )
    if not answerable:
        raise SystemExit("没有可回答题可评测。")

    selected = answerable + unanswerable
    existing = load_samples()
    signature = _generation_config(config)
    print(
        f"ragas={ragas_version} judge={args.judge_model} "
        f"answer_model={config.LLM_MODEL} rerank_enabled={config.RERANK_ENABLED} "
        f"selected_answerable={len(answerable)}/{total_answerable} "
        f"selected_unanswerable={len(unanswerable)}",
        flush=True,
    )

    if args.score_only:
        missing = [
            q["id"]
            for q in answerable
            if not _cache_valid(existing.get(q["id"]), q, signature)
        ]
        if missing:
            raise SystemExit(
                f"--score-only 缺少与当前生成配置匹配的缓存样本：{len(missing)} 道（{missing[:10]}）。"
                "\n请先按相同生成配置（包括是否 --no-rerank）运行一次生成，再执行 --score-only。"
            )
        rows = existing
        answerable_rows = [rows[q["id"]] for q in answerable]
        unanswerable_rows = [
            rows[q["id"]]
            for q in unanswerable
            if isinstance(rows.get(q["id"]), dict)
        ]
        print(f"score-only: using {len(answerable_rows)} cached answerable samples", flush=True)
    else:
        rows = generate_samples(
            selected, questions, existing, signature, args.regenerate
        )
        answerable_rows = [rows[q["id"]] for q in answerable]
        unanswerable_rows = [rows[q["id"]] for q in unanswerable]
        print("generation finished; starting RAGAS scoring", flush=True)

    scoring = score_answerable(
        answerable_rows,
        args.judge_model,
        config.DEEPSEEK_BASE_URL,
        config.DEEPSEEK_API_KEY,
    )

    generation_config = (
        answerable_rows[0].get("generation_config")
        if answerable_rows
        else signature
    ) or signature
    report = build_report(
        questions,
        answerable,
        unanswerable,
        answerable_rows,
        unanswerable_rows,
        scoring,
        generation_config,
        ragas_version,
        args.judge_model,
        args.limit,
        args.score_only,
    )
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(render_markdown(report), encoding="utf-8")

    print("RESULTS", flush=True)
    for key in SCORE_FIELDS:
        item = report["metrics"][key]
        print(
            f"{key}={_fmt_score(item['mean'])} valid={item['valid']} "
            f"missing={item['missing']} failed={item['failed']}",
            flush=True,
        )
    print(
        f"unanswerable refusal={report['unanswerable']['refused']}/"
        f"{report['unanswerable']['n']}",
        flush=True,
    )
    print(f"wrote {REPORT_JSON}", flush=True)
    print(f"wrote {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
