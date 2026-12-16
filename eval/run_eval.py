import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import config
from app.bm25_store import bm25_search
from app.reranker import RERANK_DOC_CHARS, rerank_documents
from app.retriever import restore_parents, rrf_fuse
from app.store import close_store, get_store_v2

QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
REPORT_JSON = ROOT / "eval" / "reports" / "ablation.json"
REPORT_MD = ROOT / "eval" / "reports" / "ablation.md"
TOP_K = 5


def load_questions():
    rows = []
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _page_hit(docs, question):
    gold_sources = set(question.get("gold_sources") or [])
    gold_pages = set(question.get("gold_pages") or [])

    for rank, doc in enumerate(docs, 1):
        source = doc.metadata.get("source")
        page = doc.metadata.get("page")
        if source in gold_sources and page in gold_pages:
            return rank
    return None


def _file_hit(docs, question):
    gold_sources = set(question.get("gold_sources") or [])
    return any(doc.metadata.get("source") in gold_sources for doc in docs)


def _new_stats():
    return {
        "n": 0,
        "file_hits": 0,
        "page_hits": 0,
        "rr": 0.0,
        "latencies": [],
    }


def _add_result(stats, docs, question, latency_ms):
    stats["n"] += 1
    stats["latencies"].append(latency_ms)

    if _file_hit(docs, question):
        stats["file_hits"] += 1

    rank = _page_hit(docs, question)
    if rank:
        stats["page_hits"] += 1
        stats["rr"] += 1 / rank


def _summarize(stats):
    n = max(stats["n"], 1)
    lat = sorted(stats["latencies"])
    p95 = lat[min(len(lat) - 1, int(0.95 * (len(lat) - 1)))] if lat else 0
    return {
        "n": stats["n"],
        "file_recall_at_5": round(stats["file_hits"] / n, 4),
        "page_recall_at_5": round(stats["page_hits"] / n, 4),
        "page_mrr": round(stats["rr"] / n, 4),
        "p95_ms": round(p95, 1),
    }


def main():
    questions = load_questions()
    answerable = [q for q in questions if q.get("answerable")]
    unanswerable = [q for q in questions if not q.get("answerable")]

    print(f"questions={len(questions)} answerable={len(answerable)} unanswerable={len(unanswerable)}")

    store = get_store_v2()
    stats = {mode: _new_stats() for mode in ["dense", "bm25", "rrf", "rerank"]}

    for i, q in enumerate(answerable, 1):
        print(f"[{i}/{len(answerable)}] {q['id']} {q['question'][:40]}", flush=True)

        # 1) dense child
        t0 = time.perf_counter()
        dense_docs = store.similarity_search(q["question"], k=config.DENSE_TOP_K)
        dense_metas = [doc.metadata for doc in dense_docs]
        dense_parents = restore_parents(dense_metas, TOP_K)
        _add_result(stats["dense"], dense_parents, q, (time.perf_counter() - t0) * 1000)

        # 2) bm25 child
        t0 = time.perf_counter()
        sparse_rows = bm25_search(q["question"], k=config.BM25_TOP_K)
        sparse_parents = restore_parents(sparse_rows, TOP_K)
        _add_result(stats["bm25"], sparse_parents, q, (time.perf_counter() - t0) * 1000)

        # 3) RRF
        t0 = time.perf_counter()
        fused = rrf_fuse(dense_docs, sparse_rows, config.RRF_K)
        rrf_parents = restore_parents(fused, TOP_K)
        _add_result(stats["rrf"], rrf_parents, q, (time.perf_counter() - t0) * 1000)

        # 4) RRF + parent expansion + rerank（与生产 hybrid_search 参数一致）
        t0 = time.perf_counter()
        candidates = restore_parents(fused, config.FUSION_TOP_K)
        try:
            reranked = rerank_documents(q["question"], candidates, TOP_K)
        except Exception as exc:
            print(f"  rerank failed: {exc}")
            reranked = rrf_parents
        _add_result(stats["rerank"], reranked, q, (time.perf_counter() - t0) * 1000)

    summary = {mode: _summarize(s) for mode, s in stats.items()}

    Report = {
        "n_questions": len(questions),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "top_k": TOP_K,
        "fusion_top_k": config.FUSION_TOP_K,
        "rerank_doc_chars": RERANK_DOC_CHARS,
        "note": (
            "page recall uses 0-based PDF page values stored in metadata; "
            "rerank uses production rerank_documents with one parent per candidate"
        ),
        "modes": summary,
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(Report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# v2 Retrieval Ablation",
        "",
        f"- questions: {len(questions)}",
        f"- answerable: {len(answerable)}",
        f"- unanswerable: {len(unanswerable)}",
        f"- top_k: {TOP_K}",
        f"- rerank candidates: {config.FUSION_TOP_K}; max chars per parent: {RERANK_DOC_CHARS}",
        "- page recall uses 0-based PDF page metadata",
        "",
        "| mode | File Recall@5 | Page Recall@5 | Page MRR | P95 ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in ["dense", "bm25", "rrf", "rerank"]:
        s = summary[mode]
        lines.append(
            f"| {mode} | {s['file_recall_at_5']:.3f} | "
            f"{s['page_recall_at_5']:.3f} | {s['page_mrr']:.3f} | {s['p95_ms']:.0f} |"
        )

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nRESULTS")
    for mode in ["dense", "bm25", "rrf", "rerank"]:
        s = summary[mode]
        print(
            f"{mode:7} file={s['file_recall_at_5']:.3f} "
            f"page={s['page_recall_at_5']:.3f} "
            f"mrr={s['page_mrr']:.3f} p95={s['p95_ms']:.0f}ms"
        )

    print(f"\nwrote {REPORT_MD}")
    print(f"wrote {REPORT_JSON}")

    close_store()


if __name__ == "__main__":
    main()
