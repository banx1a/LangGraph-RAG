# RAGAS 评测（2026-12-16）

指标和运行配置由 `eval/run_ragas.py` 生成，重跑脚本会覆盖本文件，人工复核段需要重新补写。逐题回答和完整上下文在 `eval/ragas_samples.jsonl`（已 gitignore）。

## 运行配置

- 生成时间：2026-12-16T16:40:51+08:00；Git commit：7e21d43；RAGAS 0.4.4
- 回答模型：deepseek-flash；裁判模型：deepseek-chat（temperature=0）；裁判 embedding：BAAI/bge-m3
- collection：`rag_v2_parent_child_bge_m3`；`rerank_enabled=False`（`--no-rerank`）
- 题目：可回答 35/35，无答案 5；limit=0；score_only=False
- 口径：`retrieved_contexts` 使用完整父块，未截断；RAGAS 指标只对非 null 的有效样本求均值，拒答不补 0；`latency_ms` 只统计 RAG 回答阶段，不含裁判；页码为 Qdrant metadata 中的 0-based 页码

## 指标

| 指标 | 均值 | 有效样本 | 缺失/NaN | 失败 |
|---|---:|---:|---:|---:|
| Faithfulness (`faithfulness`) | 0.5991 | 35 | 0 | 0 |
| AnswerRelevancy (`answer_relevancy`) | 0.5102 | 35 | 0 | 0 |
| ContextPrecisionWithReference (`context_precision_with_reference`) | 0.5048 | 35 | 0 | 0 |
| ContextRecall (`context_recall`) | 0.5575 | 35 | 0 | 0 |

## 拒答与延迟

- 可回答题：35 道中 17 道被自动判为拒答，误拒答率 0.4857，ID 为 q16–q27、q31–q35。
- 判据：trace 含 `no_answer` 节点，或回答含拒答短语。实际走 `no_answer` 的 10 道是 q16、q18–q25、q34；q17、q26、q27、q31、q32、q33、q35 由 `generate` 输出。
- 无答案题 q36–q40：5/5 拒答（1.0000），route 均为 `rag`，回答均为“资料中未找到相关内容。”。40 道题全部 route=`rag`。
- 延迟（不含裁判）：可回答题 n=35，P50=4060.0 ms，P95=7139.6 ms；无答案题 n=5，P50=3870.2 ms，P95=3964.6 ms。

## 低分案例：q16

- 问题：《复旦大学本科生管理规定与实施办法汇编》第3项是什么规定？
- 参考答案：复旦大学学士学位授予工作细则
- 模型回答：“资料中未找到相关内容。”
- 四项指标均为 0.0000；route=`rag`；query=《复旦大学本科生管理规定与实施办法汇编》第3项 规定内容；retry_count=2
- 检索上下文来自 `03_复旦大学本科生管理规定与实施办法汇编.pdf` 第 1、3、13、22 页（0-based metadata），是封面、前言和条文页，没有目录页。

## 复现

基础解释器安装 `requirements.txt`，评测虚拟环境安装 `requirements-eval.txt` 后：

```powershell
.venv-eval\Scripts\python.exe eval\run_ragas.py --limit 3 --no-rerank
.venv-eval\Scripts\python.exe eval\run_ragas.py --no-rerank
.venv-eval\Scripts\python.exe eval\run_ragas.py --score-only --no-rerank
```

## 局限

- 只有 40 题、5 篇 PDF，单次 LLM 裁判结果有随机性，适合做项目内回归，不足以外推到所有中文文档。
- 5 道无答案题不计入 RAGAS 指标，只用自定义拒答判据统计；这不是 RAGAS 官方指标。
- 检索上下文取完整父块，长上下文和题面长度差异会影响裁判判断。
- 本次关闭了 rerank，与 Docker 默认配置不同；本地 8GB 内存同时加载 BGE-M3 和 reranker 有耗尽风险。

## 人工复核

与 2026-12-15 的同条件运行相比，四项均值略升：Faithfulness 0.5944 → 0.5991、AnswerRelevancy 0.4995 → 0.5102、ContextPrecisionWithReference 0.4833 → 0.5048、ContextRecall 0.5289 → 0.5575。Faithfulness 的有效样本从 33/35 变为 35/35，上次 q26、q33 因裁判输出超长失败。误拒答率仍是 17/35，无答案题 5/5，40 题全部走 `rag`。两次名单仅小幅变化：q29 这次给出了带引用回答，q32 新被计入。样本这么小，均值上升不能说明模型有显著改进。

17/35 是偏严的告警口径，不等于 17 道完全没有回答。例如 q32 实际给出了入学与注册环节的 4 条带引用回答，只在说明缺少具体日期时出现了“资料中未找到”，仍被启发式判为拒答；q17、q26、q27、q31、q33、q35 也是部分回答后补充资料不足。RAGAS 均值只对有效分数求平均，q17、q26、q32 的 faithfulness 为 1.0 或接近 1.0，不能读成模型幻觉。

低分主要来自检索没把正文送进上下文，以及评分/生成没有用上已有内容：

- 复旦大学汇编 q16–q20（5/5）：问的是目录第 3/11/16/17/18 项是什么规定，最终上下文却是封面、前言和条文页，未命中目录页；其中 q16、q18–q20 走 `no_answer`（retry=2），q17 由生成节点说明找不到目录。
- Think Python q21–q25（5/5）：上下文多是实验室安全题库或教材前言/其他章节，没有召回到 list、tuple、dict、None、range 的定义；q24 的 context_recall=1.0、context_precision=0.25 仍拒答，说明问题不只是向量召回。
- GB/T 45654 q26、q27、q31、q35：只命中封面、参考文献或安全题库，缺少适用范围、安全要求等正文；q31 问实验室火灾应急处置步骤，只命中职责、演练等零散条款。
- summary 类 q31、q33、q34、q35（4/5）：缺少总结性正文，q34 命中的是安全题库和 Think Python 前言。q28、q29、q30 检索到了 GB/T 正文，给出带引用的有效回答；q29 上次拒答，这次 retry=2 后成功。

后续优先把“可回答题误拒答率”作为主回归指标，并人工核对自动判据的边界样本。检索消融中，20 候选、2000 字截断的 rerank 在 CPU 上增量 P95 约 27.4 秒，RRF 为 13 ms；不能假设开启 rerank 就能解决误拒答，需要在内存足够的机器上单独验证。检索侧的诊断方向包括目录页召回、父子块粒度、RRF 权重、查询扩展以及文档评分 Prompt 是否过严。
