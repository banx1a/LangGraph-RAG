# v2 Retrieval Ablation

- questions: 40
- answerable: 35
- unanswerable: 5
- top_k: 5
- rerank candidates: 20; max chars per parent: 2000
- page recall uses 0-based PDF page metadata

| mode | File Recall@5 | Page Recall@5 | Page MRR | P95 ms |
|---|---:|---:|---:|---:|
| dense | 0.686 | 0.457 | 0.353 | 140 |
| bm25 | 0.857 | 0.571 | 0.500 | 36 |
| rrf | 0.857 | 0.514 | 0.374 | 13 |
| rerank | 0.971 | 0.657 | 0.610 | 27410 |
