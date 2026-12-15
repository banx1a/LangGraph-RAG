#三个Prompt分别负责三件事，不让一个Prompt干三件事
from langchain_core.prompts import ChatPromptTemplate


REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是查询改写器。"
            "把用户问题改写成适合向量检索的短查询。"
            "保留人名、机构、时间、限定词和关键术语；"
            "不要回答问题；只输出改写后的查询，不要解释。",
        ),
        (
            "human",
            "最近对话：\n{history}\n\n"
            "原问题：{question}\n"
            "改写查询：",
        ),
    ]
)


GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是检索相关性评分器。"
            "判断每个候选文档是否包含回答问题的信息。"
            "只返回相关文档的编号（从 1 开始）；"
            "没有相关文档就返回空列表。"
            "不要回答原问题，不要编造文档内容。",
        ),
        (
            "human",
            "问题：{question}\n\n"
            "候选文档：\n{docs}\n\n"
            "请返回相关文档编号。",
        ),
    ]
)


GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是一个严谨的知识库问答助手。"
            "只根据资料回答，不要使用资料以外的知识。"
            "资料中没有答案时，直接说“资料中未找到”，不要编造。"
            "回答尽量分点，每个结论后用 [1][2] 标注来源。",
        ),
        (
            "human",
            "最近对话：\n{history}\n\n"
            "资料：\n{context}\n\n"
            "问题：{question}\n\n"
            "请回答并标注引用编号：",
        ),
    ]
)