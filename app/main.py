from app import config
from app.graph import ask
from app.rag import build_citations
from app.store import close_store


def main():
    print("RAG v1（LangGraph Agentic RAG）已启动")
    print(f"模型：{config.LLM_MODEL}")
    print(f"最大改写次数：{config.MAX_RETRIES}")
    print("输入 q 退出。")

    try:
        while True:
            question = input("\n问题：").strip()

            if question.lower() in {"q", "quit", "exit"}:
                break
            if not question:
                continue

            try:
                answer, docs, state = ask(question,thread_id="cli")
            except Exception as exc:
                print(f"\n出错：{exc}")
                continue

            print(f"\n[改写查询] {state['query']}")
            print(f"[改写次数] {state['retry_count']}")
            print(f"[评分理由] {state['grade_reason']}")

            print("\n回答：")
            print(answer)

            print("\n来源：")
            for citation in build_citations(docs):
                print(
                    f"[{citation['index']}] "
                    f"{citation['source']} 第{citation['page']}页 "
                    f"({citation['category']})"
                )
    finally:
        close_store()


if __name__ == "__main__":
    main()