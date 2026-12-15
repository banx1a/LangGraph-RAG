from app import config
from app.rag import answer_question, build_citations
from app.store import close_store


def main():
    print("RAG v0 已启动")
    print(f"模型：{config.LLM_MODEL}")
    print("输入 q 退出。")

    try:
        while True:
            question = input("\n问题：").strip()

            if question.lower() in {"q", "quit", "exit"}:
                break
            if not question:
                continue

            try:
                answer, docs = answer_question(question)
            except Exception as exc:
                print(f"\n出错：{exc}")
                continue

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
