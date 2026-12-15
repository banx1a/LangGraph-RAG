import os

# 本项目 v0 不使用 LangSmith；如需要追踪，把这行改成 "true" 并配置 key
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_TRACING", "false")
os.environ.setdefault("LANGSMITH_TRACING", "false")
