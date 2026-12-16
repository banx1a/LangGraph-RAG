# data/ 语料说明

原始 PDF 不提交到 Git。运行前把下面 5 篇 PDF 放到 `data/`，文件名需要与 `eval/questions.jsonl` 中的 `gold_sources` 一致：

| 文件名 | 内容 |
|---|---|
| `01_清华大学本科生学籍管理规定.pdf` | 高校学籍管理规定 |
| `03_复旦大学本科生管理规定与实施办法汇编.pdf` | 高校本科生管理规定 |
| `09_上海商学院实验室安全手册.pdf` | 校园/实验室安全教育题库 |
| `11_Think_Python_2e.pdf` | Think Python 第二版（开源教材） |
| `16_GBT_45654-2025_生成式人工智能服务安全基本要求.pdf` | 生成式人工智能服务安全国家标准 |

请从学校官网、标准公开系统或作者/出版社公开页面获取正版副本。

- 消融评测的 `gold_pages` 按这 5 篇 PDF 的 0-based 页码标注。
- 替换 PDF 后需要运行 `python scripts/init_project.py --reindex` 重建索引，并同步修改 `eval/questions.jsonl`，否则评测结果不可比。
- PDF 和生成的索引都不入库。
