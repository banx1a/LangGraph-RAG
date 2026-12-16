# eval

## questions.jsonl

每行一个 JSON：

    {
      "id": "q01",
      "type": "fact",
      "question": "...",
      "reference_answer": "...",
      "gold_sources": ["09_上海商学院实验室安全手册.pdf"],
      "gold_pages": [448],
      "answerable": true
    }

- gold_pages 使用 Qdrant metadata 中的 0-based PDF 页码。
- 无答案题：gold_sources 为空，answerable 为 false。

## run_eval.py

    .venv\Scripts\python.exe -m eval.run_eval

输出：

- eval/reports/ablation.json
- eval/reports/ablation.md

当前模式：dense、bm25、rrf、rerank。

检索脚本复用生产代码的 `rrf_fuse`、`restore_parents` 和 `rerank_documents`：
rerank 候选数为 `config.FUSION_TOP_K`（20），每个父块最多截断 2000 字。
仓库中的 `ablation.md` / `ablation.json` 和 README 消融表为 2026-12-16 按上述配置重跑的结果。

## run_ragas.py

`run_ragas.py` 生成 `docs/eval/v4_ragas.md` 与 `eval/reports/ragas.json`，逐题回答与完整上下文在 `eval/ragas_samples.jsonl`（已 gitignore）。
2026-12-16 的重跑使用 `--no-rerank`，运行配置、指标和人工复核见 `docs/eval/v4_ragas.md`。
