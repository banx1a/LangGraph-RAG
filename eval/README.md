# eval

## 数据集

`questions.jsonl` 每行一道题：

```json
{
  "id": "q01",
  "type": "fact",
  "question": "...",
  "reference_answer": "...",
  "gold_sources": ["09_上海商学院实验室安全手册.pdf"],
  "gold_pages": [448],
  "answerable": true
}
```

`gold_pages` 使用 Qdrant metadata 中的 0-based PDF 页码；无答案题的 `gold_sources` 为空，`answerable` 为 `false`。

## 检索消融

```powershell
.venv\Scripts\python.exe -m eval.run_eval
```

脚本输出 `eval/reports/ablation.json` 和 `eval/reports/ablation.md`，模式为 dense、bm25、rrf、rerank。检索复用生产代码的 `rrf_fuse`、`restore_parents` 和 `rerank_documents`：rerank 候选数为 `config.FUSION_TOP_K`（20），每个父块最多截断 2000 字。

仓库中的 `ablation.md` / `ablation.json` 和 README 消融表是 2026-12-16 按上述配置重跑的结果。

## RAGAS

`run_ragas.py` 生成 `docs/eval/v4_ragas.md` 和 `eval/reports/ragas.json`；逐题回答与完整上下文在 `eval/ragas_samples.jsonl`（已 gitignore）。2026-12-16 的重跑使用 `--no-rerank`，运行配置、指标和人工复核见 [`docs/eval/v4_ragas.md`](../docs/eval/v4_ragas.md)。
