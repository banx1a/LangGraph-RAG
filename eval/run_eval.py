import json
import time
from pathlib import Path

from langchain_core.documents import Document

from app import config
from app.bm25_store import bm25_search
from app.parent_store import get_parent
from app.reranker import rerank_documents
from app.store import close_store, get_store_v2


QUESTIONS_PATH = Path("eval/questions.jsonl")
REPORT_JSON = Path("eval/reports/ablation.json")
REPORT_MD = Path("eval/reports/ablation.md")
TOP_K = 5
RERANK_CANDIDATES = 8
RERANK_CHARS = 500


def load_questions():
    rows = []
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _meta_from_doc(doc):
    return dict(doc.metadata)


def _rrf(dense_metas, sparse_rows, k=60):
    scores = {}
    payload = {}

    for rank, meta in enumerate(dense_metas):
        chunk_id = meta.get("chunk_id")
        if not chunk_id:
            continue
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
        payload[chunk_id] = meta

    for rank, row in enumerate(sparse_rows):
        chunk_id = row.get("chunk_id")
        if not chunk_id:
            continue
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
        payload.setdefault(chunk_id, row)

    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [payload[chunk_id] for chunk_id, _ in ordered]


def _parent_docs(metas, limit):
    docs = []
    seen = set()

    for meta in metas:
        parent_id = meta.get("parent_id")
        if not parent_id or parent_id in seen:
            continue
        seen.add(parent_id)

        parent = get_parent(parent_id)
        if not parent:
            continue

        docs.append(
            Document(
                page_content=parent["text"],
                metadata={
                    "parent_id": parent_id,
                    "source": parent["source"],
                    "page": parent["page"],
                    "category": parent["category"],
                },
            )
        )

        if len(docs) >= limit:
            break

    return docs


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
        dense_metas = [_meta_from_doc(d) for d in dense_docs]
        dense_parents = _parent_docs(dense_metas, TOP_K)
        _add_result(stats["dense"], dense_parents, q, (time.perf_counter() - t0) * 1000)

        # 2) bm25 child
        t0 = time.perf_counter()
        sparse_rows = bm25_search(q["question"], k=config.BM25_TOP_K)
        sparse_parents = _parent_docs(sparse_rows, TOP_K)
        _add_result(stats["bm25"], sparse_parents, q, (time.perf_counter() - t0) * 1000)

        # 3) RRF
        t0 = time.perf_counter()
        fused = _rrf(dense_metas, sparse_rows, config.RRF_K)
        rrf_parents = _parent_docs(fused, TOP_K)
        _add_result(stats["rrf"], rrf_parents, q, (time.perf_counter() - t0) * 1000)

        # 4) RRF + parent expansion + rerank
        t0 = time.perf_counter()
        candidates = _parent_docs(fused, RERANK_CANDIDATES)
        # 控制 rerank 输入长度，CPU 上否则会非常慢
        short_candidates = [
            Document(page_content=d.page_content[:RERANK_CHARS], metadata=d.metadata)
            for d in candidates
        ]
        try:
            reranked = rerank_documents(q["question"], short_candidates, TOP_K)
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
        "note": "page recall uses 0-based PDF page values stored in metadata",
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
