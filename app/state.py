from typing import TypedDict

from pydantic import BaseModel, Field
from langchain_core.documents import Document


class GradeResult(BaseModel):
    """LLM 评分器的结构化输出。"""

    relevant_indices: list[int] = Field(
        default_factory=list,
        description="相关文档的编号，从 1 开始；没有相关文档就返回空列表",
    )
    reason: str = Field(default="", description="简短理由")


class RAGState(TypedDict):
    question: str          # 用户原始问题
    query: str             # 改写后的检索查询(会被rewrite节点改写)
    docs: list[Document]   # 第一次检索结果
    relevant_docs: list[Document]  # 评分后保留的文档
    answer: str            # 最终回答
    retry_count: int       # 已经改写了几次(控制循环次数)
    max_retries: int       # 最大改写次数
    grade_reason: str      # 评分理由，调试用
    history: list[dict]