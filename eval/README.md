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

    D:\python3.13\python.exe -m eval.run_eval

输出：

- eval/reports/ablation.json
- eval/reports/ablation.md

当前模式：dense、bm25、rrf、rerank。
