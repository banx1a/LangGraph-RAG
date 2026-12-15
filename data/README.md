# data/ 语料说明

原始 PDF 不纳入 Git（体积和版权考虑）。运行前把 5 篇 PDF 放到本目录，文件名必须与 `eval/questions.jsonl` 中的 `gold_sources` 一致：

| 文件名 | 内容 |
|---|---|
| `01_清华大学本科生学籍管理规定.pdf` | 高校学籍管理规定 |
| `03_复旦大学本科生管理规定与实施办法汇编.pdf` | 高校本科生管理规定 |
| `09_上海商学院实验室安全手册.pdf` | 校园/实验室安全教育题库 |
| `11_Think_Python_2e.pdf` | Think Python 第二版（开源教材） |
| `16_GBT_45654-2025_生成式人工智能服务安全基本要求.pdf` | 生成式人工智能服务安全国家标准 |

请从学校官网、标准公开系统或出版社/作者公开页面获取正版副本。

说明：

- 消融评测的 `gold_pages` 按这 5 篇 PDF 的 0-based 页码标注。
- 替换 PDF 后需要重新运行 `python -m app.ingest_v2` 或 `python scripts/init_project.py --reindex`，并同步修改 `eval/questions.jsonl`，否则评测结果不可比。
- 项目不会把 PDF 或生成的索引提交到 Git。
